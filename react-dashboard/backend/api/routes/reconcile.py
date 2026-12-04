"""
Hierarchical reconciliation routes for coherent time series forecasting.
"""

from fastapi import APIRouter, HTTPException
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
import json
import logging

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory

router = APIRouter()
logger = logging.getLogger(__name__)


# ============================================================================
# Pydantic Models
# ============================================================================


class HierarchySpecRequest(BaseModel):
    """Hierarchy specification for reconciliation."""
    group_columns: List[str] = Field(
        ..., description="Column names defining the hierarchy from top to bottom"
    )
    total_name: str = Field(
        "Total", description="Name for the top-level total series"
    )


class ReconcileRequest(BaseModel):
    """Request to reconcile forecasts."""
    workflow_id: str = Field(..., description="Workflow/job ID containing fitted results")
    hierarchy_spec: HierarchySpecRequest = Field(
        ..., description="Hierarchy specification"
    )
    method: str = Field(
        "bottom_up", description="Reconciliation method to use"
    )
    method_params: Optional[Dict[str, Any]] = Field(
        None, description="Additional parameters for the method"
    )
    new_data_file_id: Optional[str] = Field(
        None,
        description=(
            "Uploaded file id of held-out / new data. When set, the stored "
            "NestedWorkflowFit (<workflow_id>_nested.pkl) forecasts this data and "
            "the forecasts are reconciled out-of-sample. Omit for the in-sample path."
        ),
    )
    model_id: Optional[str] = Field(
        None,
        description="Key of the nested fit in the job (required when the job holds several)",
    )


class CompareReconcileRequest(BaseModel):
    """Request to compare multiple reconciliation methods."""
    workflow_id: str = Field(..., description="Workflow/job ID containing fitted results")
    hierarchy_spec: HierarchySpecRequest = Field(
        ..., description="Hierarchy specification"
    )
    methods: List[str] = Field(
        ["bottom_up", "top_down", "mint_ols"],
        description="Methods to compare"
    )


class ReconcileMethodInfo(BaseModel):
    """Metadata for a reconciliation method."""
    name: str
    description: str
    params: List[Dict[str, Any]] = Field(
        default_factory=list, description="Method parameters"
    )


class ReconcileResult(BaseModel):
    """Result of reconciliation."""
    method: str
    is_coherent: bool
    coherence_score: float = Field(
        ..., description="1.0 if coherent, else ratio of coherent constraints"
    )
    reconciled_forecasts: Dict[str, List[float]] = Field(
        ..., description="Series name -> reconciled forecast values"
    )
    base_forecasts: Dict[str, List[float]] = Field(
        ..., description="Series name -> original forecast values"
    )
    adjustment_magnitude: Dict[str, float] = Field(
        ..., description="Series name -> mean absolute adjustment"
    )
    n_series: int
    n_bottom: int
    levels: List[str]
    warnings: List[str] = Field(
        default_factory=list,
        description="Non-fatal notes, e.g. training dates dropped when aligning residuals",
    )


class CompareReconcileResult(BaseModel):
    """Result of comparing multiple reconciliation methods."""
    methods: List[str]
    results: Dict[str, ReconcileResult]
    summary: Dict[str, Any]
    failed: Dict[str, str] = Field(default_factory=dict)


class CoherenceResult(BaseModel):
    """Result of coherence check."""
    workflow_id: str
    is_coherent: bool
    coherence_score: float
    violations: List[Dict[str, Any]] = Field(
        default_factory=list, description="List of coherence violations"
    )
    n_series: int
    n_bottom: int
    levels: List[str]


# ============================================================================
# Constants
# ============================================================================


RECONCILE_METHODS = {
    "bottom_up": ReconcileMethodInfo(
        name="bottom_up",
        description="Bottom-up: aggregate bottom-level forecasts upward. Simplest approach, keeps bottom series unchanged.",
        params=[]
    ),
    "top_down": ReconcileMethodInfo(
        name="top_down",
        description="Top-down: disaggregate top-level forecast using historical proportions.",
        params=[
            {
                "name": "method",
                "type": "string",
                "default": "average_proportions",
                "options": ["average_proportions", "proportions_of_averages"],
                "description": "Method for computing disaggregation proportions"
            }
        ]
    ),
    "mint_ols": ReconcileMethodInfo(
        name="mint_ols",
        description="MinTrace OLS: optimal reconciliation minimizing trace of error covariance (identity weighting).",
        params=[]
    ),
    "mint_wls": ReconcileMethodInfo(
        name="mint_wls",
        description="MinTrace WLS: weighted least squares using diagonal variance weighting. Requires residuals.",
        params=[]
    ),
    "mint_shrink": ReconcileMethodInfo(
        name="mint_shrink",
        description="MinTrace Shrinkage: Ledoit-Wolf shrinkage covariance estimator. Requires residuals.",
        params=[]
    ),
    "optimal_combination": ReconcileMethodInfo(
        name="optimal_combination",
        description="Optimal Combination: OLS-based combination (equivalent to MinTrace OLS).",
        params=[]
    ),
}


_RESIDUAL_METHODS = {"mint_wls", "mint_shrink"}


def _residuals_for(method_name: str, residuals_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Only residual-based methods receive a residual frame. OLS and bottom-up do not."""
    if method_name not in _RESIDUAL_METHODS:
        return None
    return residuals_df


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


def _extract_forecasts_df(results: Dict[str, Any]) -> pd.DataFrame:
    """Extract forecasts as a DataFrame from workflow results.

    Looks for nested/grouped forecast outputs and builds a DataFrame
    with series columns matching hierarchy names.
    """
    # Check for nested forecasts (group-level outputs)
    nested_outputs = results.get("nested_outputs", {})
    if nested_outputs:
        series_data = {}
        for group_name, group_data in nested_outputs.items():
            if isinstance(group_data, dict):
                preds = group_data.get("predictions", group_data.get(".pred", []))
                if preds:
                    series_data[group_name] = preds
            elif isinstance(group_data, list):
                series_data[group_name] = group_data

        if series_data:
            return pd.DataFrame(series_data)

    # Check for outputs with group column. The executor writes observation-level
    # records (date / actuals / fitted / forecast / residuals / split / group),
    # never a ``.pred`` column, so pivot ``group`` using the per-group forecast
    # series. Prefer ``forecast`` (out-of-sample) and fall back to ``fitted``.
    outputs = results.get("outputs", [])
    if outputs and isinstance(outputs, list) and len(outputs) > 0:
        df = pd.DataFrame(outputs)
        if "group" in df.columns:
            value_col = None
            if "forecast" in df.columns and df["forecast"].notna().any():
                value_col = "forecast"
            elif "fitted" in df.columns and df["fitted"].notna().any():
                value_col = "fitted"

            if value_col is not None:
                series_data: Dict[str, List[float]] = {}
                for group_name, group_df in df.groupby("group"):
                    # Keep only rows that have a value in the chosen column,
                    # so train rows with NaN forecast do not produce NaN series.
                    vals = group_df[value_col].dropna()
                    if len(vals) == 0 and value_col == "forecast" and "fitted" in group_df.columns:
                        vals = group_df["fitted"].dropna()
                    if len(vals) > 0:
                        series_data[str(group_name)] = vals.tolist()

                if series_data:
                    # Align all series to the shortest length so columns share
                    # a common row index (reconciliation operates row-wise).
                    min_len = min(len(v) for v in series_data.values())
                    aligned = {k: v[-min_len:] for k, v in series_data.items()}
                    return pd.DataFrame(aligned)

    # Check for forecast data
    forecasts = results.get("forecasts", {})
    if forecasts:
        return pd.DataFrame(forecasts)

    raise HTTPException(
        status_code=404,
        detail=(
            "No forecast data found in results. The results must contain "
            "per-group 'outputs' with a 'group' column and a 'forecast' or "
            "'fitted' column. Run a nested or grouped workflow first."
        )
    )


def _build_method(method_name: str, method_params: Optional[Dict[str, Any]] = None):
    """Build a reconciliation method instance from name and params."""
    from py_reconcile import BottomUp, TopDown, MinTrace, OptimalCombination

    params = method_params or {}

    if method_name == "bottom_up":
        return BottomUp()
    elif method_name == "top_down":
        td_method = params.get("method", "average_proportions")
        return TopDown(method=td_method)
    elif method_name == "mint_ols":
        return MinTrace(variant="ols")
    elif method_name == "mint_wls":
        return MinTrace(variant="wls")
    elif method_name == "mint_shrink":
        return MinTrace(variant="mint_shrink")
    elif method_name == "optimal_combination":
        return OptimalCombination()
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method '{method_name}'. Valid methods: {list(RECONCILE_METHODS.keys())}"
        )


def _aligned_residuals(results: Dict[str, Any], forecasts_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Pivot per-group training residuals onto a common date index.

    Returns one column per forecast series, covering every training row
    present for all of them (inner join on date). The frame holds bottom
    series only; ``_run_reconciliation`` aggregates it up the hierarchy.
    """
    outputs = results.get("outputs", [])
    if not isinstance(outputs, list) or not outputs:
        return None
    frame = pd.DataFrame(outputs)
    if "group" not in frame.columns or "residuals" not in frame.columns:
        return None
    frame["residuals"] = pd.to_numeric(frame["residuals"], errors="coerce")
    frame = frame.dropna(subset=["residuals"])
    if "split" in frame.columns and (frame["split"] == "train").any():
        frame = frame[frame["split"] == "train"]
    if frame.empty:
        return None
    frame = frame.assign(group=frame["group"].astype(str))
    if any(col not in set(frame["group"]) for col in forecasts_df.columns):
        return None
    frame = frame[frame["group"].isin(list(forecasts_df.columns))]
    if "date" in frame.columns:
        residual_df = frame.pivot_table(
            index="date", columns="group", values="residuals", aggfunc="first"
        ).dropna(how="any")
    else:
        series = {g: gdf["residuals"].tolist() for g, gdf in frame.groupby("group")}
        width = min(len(v) for v in series.values())
        residual_df = pd.DataFrame({g: v[-width:] for g, v in series.items()})
    if len(residual_df) == 0:
        return None
    return residual_df[list(forecasts_df.columns)].reset_index(drop=True)


def _hierarchy_residuals(
    residuals_df: Optional[pd.DataFrame], hierarchy: Any, forecast_cols: List[str]
) -> Optional[pd.DataFrame]:
    """Aggregate bottom-level residuals to every hierarchy node via the S matrix."""
    if residuals_df is None:
        return None
    bottom = pd.DataFrame(index=residuals_df.index)
    for col in forecast_cols:
        if col not in residuals_df.columns:
            return None
        target = col if col in hierarchy.bottom_names else next(
            (b for b in hierarchy.bottom_names if col in b), None
        )
        if target is None:
            return None
        bottom[target] = residuals_df[col].values
    if any(b not in bottom.columns for b in hierarchy.bottom_names):
        return None
    mat = bottom[list(hierarchy.bottom_names)].to_numpy() @ np.asarray(hierarchy.S).T
    return pd.DataFrame(mat, columns=list(hierarchy.names), index=residuals_df.index)


def _run_reconciliation(
    forecasts_df: pd.DataFrame,
    hierarchy_spec_req: HierarchySpecRequest,
    method_name: str,
    method_params: Optional[Dict[str, Any]] = None,
    residuals_df: Optional[pd.DataFrame] = None,
) -> ReconcileResult:
    """Run reconciliation and return structured result."""
    from py_reconcile import HierarchySpec, reconcile

    # Build hierarchy from the forecast data and group columns
    # The group columns define how series are named in the hierarchy
    group_cols = hierarchy_spec_req.group_columns

    # Build hierarchy spec from the forecast DataFrame
    # We need to create a mapping DataFrame from the series names
    series_names = list(forecasts_df.columns)

    # Parse series names back into group columns
    # Series names from HierarchySpec.from_groups are like "East/S1" for levels [region, store]
    group_data_rows = []
    for name in series_names:
        parts = name.split("/")
        if len(parts) == len(group_cols):
            row = {col: part for col, part in zip(group_cols, parts)}
            group_data_rows.append(row)

    if not group_data_rows:
        # Series names may already be simple names; try building with single column
        if len(group_cols) == 1:
            group_data_rows = [{group_cols[0]: name} for name in series_names]
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Cannot parse series names into group columns {group_cols}. "
                    f"Series names found: {series_names[:5]}"
                )
            )

    group_df = pd.DataFrame(group_data_rows)
    hierarchy = HierarchySpec.from_groups(
        group_df, levels=group_cols, total_name=hierarchy_spec_req.total_name
    )

    # Build base forecasts DataFrame with all hierarchy series
    # Start with the bottom-level forecasts from the input
    base_df = pd.DataFrame(index=forecasts_df.index)

    # Map input columns to hierarchy bottom names
    for col in forecasts_df.columns:
        # Try exact match first
        if col in hierarchy.names:
            base_df[col] = forecasts_df[col].values
            continue
        # Try joining group columns
        for bname in hierarchy.bottom_names:
            if col == bname or col in bname:
                base_df[bname] = forecasts_df[col].values
                break

    # Fill in aggregated series by summing bottom-level
    for i, name in enumerate(hierarchy.names):
        if name not in base_df.columns:
            # Use the summing matrix row to aggregate
            s_row = hierarchy.S[i]
            val = np.zeros(len(forecasts_df))
            for j, bname in enumerate(hierarchy.bottom_names):
                if bname in base_df.columns and s_row[j] > 0:
                    val += s_row[j] * base_df[bname].values
            base_df[name] = val

    # Build method and reconcile
    method = _build_method(method_name, method_params)
    result = reconcile(
        base_df,
        hierarchy,
        method,
        residuals=_residuals_for(
            method_name,
            _hierarchy_residuals(residuals_df, hierarchy, list(forecasts_df.columns)),
        ),
    )

    # Compute adjustment magnitudes
    adjustments = {}
    for name in hierarchy.names:
        if name in result.forecasts.columns and name in base_df.columns:
            diff = np.abs(
                result.forecasts[name].values - base_df[name].values
            )
            adjustments[name] = float(np.mean(diff))

    # Build response
    reconciled_dict = {
        name: result.forecasts[name].tolist()
        for name in hierarchy.names
        if name in result.forecasts.columns
    }
    base_dict = {
        name: base_df[name].tolist()
        for name in hierarchy.names
        if name in base_df.columns
    }

    is_coherent = result.coherence_check()

    return ReconcileResult(
        method=method_name,
        is_coherent=is_coherent,
        coherence_score=1.0 if is_coherent else 0.0,
        reconciled_forecasts=reconciled_dict,
        base_forecasts=base_dict,
        adjustment_magnitude=adjustments,
        n_series=hierarchy.n_total,
        n_bottom=hierarchy.n_bottom,
        levels=list(hierarchy.levels),
    )


# ============================================================================
# Route Handlers
# ============================================================================


@router.get("/methods", response_model=List[ReconcileMethodInfo])
async def get_methods() -> List[ReconcileMethodInfo]:
    """
    List available reconciliation methods.

    Returns metadata for each method including description and parameters.
    """
    return list(RECONCILE_METHODS.values())


def _load_new_data(file_id: str) -> pd.DataFrame:
    """Load an uploaded csv/parquet file by id (404 when unknown)."""
    validate_safe_id(file_id, "new_data_file_id")
    for ext in (".csv", ".parquet", ".pq"):
        path = settings.UPLOAD_DIR / f"{file_id}{ext}"
        validate_path_within_directory(path, settings.UPLOAD_DIR)
        if path.exists():
            # Same loader (and date/time parsing) as the training path, so a
            # fit trained on timestamps does not see string dates here.
            from api.routes.data import _get_data

            try:
                return _get_data(file_id).copy()
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Could not read file '{file_id}': {exc}"
                ) from exc
    raise HTTPException(status_code=404, detail=f"Data file '{file_id}' not found")


def _load_nested_fit(job_id: str, model_id: Optional[str]) -> Any:
    """Load a persisted NestedWorkflowFit from ``<job_id>_nested.pkl``."""
    from services.fit_store import load_nested_fits

    validate_safe_id(job_id, "workflow_id")
    path = settings.RESULTS_DIR / f"{job_id}_nested.pkl"
    validate_path_within_directory(path, settings.RESULTS_DIR)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"No nested fit stored for job {job_id}. Out-of-sample reconciliation "
                "needs a nested (per-group) run that saved its fits."
            ),
        )
    try:
        fits = load_nested_fits(path)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load nested fits: {exc}"
        ) from exc
    if not isinstance(fits, dict) or not fits:
        raise HTTPException(status_code=404, detail="Nested fits file is empty.")
    if model_id is None:
        if len(fits) > 1:
            raise HTTPException(
                status_code=400,
                detail=f"Multiple nested workflows found; pass model_id. Available: {list(fits)}",
            )
        model_id = next(iter(fits))
    if model_id not in fits:
        raise HTTPException(
            status_code=404,
            detail=f"Nested workflow '{model_id}' not found. Available: {list(fits)}",
        )
    fit = fits[model_id]
    if not hasattr(fit, "reconcile") or not hasattr(fit, "group_fits"):
        raise HTTPException(
            status_code=422, detail="Stored object is not a NestedWorkflowFit."
        )
    return fit


# Message prefix of the in-sample notice NestedWorkflowFit.reconcile emits when
# new_data is None; the OOS route filters only this one.
_IN_SAMPLE_WARNING = r"reconcile\(\): new_data=None"


def _oos_residual_frame(
    nested: Any, bottom_of: Dict[str, str]
) -> "tuple[Optional[pd.DataFrame], Optional[str]]":
    """Training residuals of the groups in ``bottom_of``, aligned on date.

    Each group's train-split residuals come from ``extract_outputs()``. When
    every group carries a ``date`` column the residuals are pivoted on date
    and inner-joined, so the covariance only pairs residuals from the same
    period (as the in-sample ``_aligned_residuals`` does). Groups with
    different training spans therefore keep only their common dates; the
    returned note says how many dates were dropped. Without dates the last
    common-length tail of each group is used, and the note says so when the
    groups' training lengths differ.

    Returns ``(frame, note)``; ``frame`` has one column per bottom name
    (``"region/store"``) or is ``None`` when no group has residuals.
    """
    dated: Dict[str, pd.Series] = {}
    positional: Dict[str, np.ndarray] = {}
    for group, group_fit in nested.group_fits.items():
        name = bottom_of.get(str(group))
        if name is None:
            continue
        try:
            outputs = group_fit.extract_outputs()[0]
        except Exception as exc:  # noqa: BLE001 - one bad group must not hide the rest
            logger.warning(f"Residual extraction failed for group {group}: {exc}")
            continue
        train = outputs[outputs["split"] == "train"] if "split" in outputs.columns else outputs
        if "residuals" in train.columns:
            resid = pd.to_numeric(train["residuals"], errors="coerce")
        elif {"actuals", "fitted"} <= set(train.columns):
            resid = pd.to_numeric(train["actuals"], errors="coerce") - pd.to_numeric(
                train["fitted"], errors="coerce"
            )
        else:
            continue
        positional[name] = resid.dropna().to_numpy()
        if "date" in train.columns and train["date"].notna().all():
            s = pd.Series(resid.to_numpy(), index=pd.to_datetime(train["date"]).to_numpy())
            dated[name] = s[~s.index.duplicated(keep="first")].dropna()
    if not positional:
        return None, None

    if len(dated) == len(positional):
        # Inner-join on the common dates BEFORE building the frame. Building
        # ``pd.DataFrame(dated)`` first would densify the union of every
        # group's dates (n_groups x n_union cells), so groups with disjoint
        # training spans could make one request allocate unbounded memory.
        # The union is only counted (an Index, linear in the input rows).
        all_dates = pd.Index([])
        common: Optional[pd.Index] = None
        for series in dated.values():
            all_dates = all_dates.union(series.index)
            common = series.index if common is None else common.intersection(series.index)
        common = common.sort_values()
        frame = pd.DataFrame(
            {name: series.reindex(common).to_numpy() for name, series in dated.items()},
            index=common,
        )
        dropped = len(all_dates) - len(frame)
        if frame.empty:
            raise HTTPException(
                status_code=400,
                detail=(
                    "The groups' training periods share no common date, so their "
                    "residuals cannot be aligned for a covariance-based method. "
                    "Use bottom_up/top_down/mint_ols or refit on overlapping periods."
                ),
            )
        note = None
        if dropped:
            note = (
                f"Residuals aligned on {len(frame)} common training date(s); "
                f"{dropped} of {len(all_dates)} date(s) not shared by every group "
                "were dropped from the covariance estimate."
            )
        return frame, note

    width = min(len(v) for v in positional.values())
    frame = pd.DataFrame({b: v[-width:] for b, v in positional.items()})
    if len({len(v) for v in positional.values()}) == 1:
        return frame, None
    note = (
        "Fitted outputs carry no date column, so residuals were aligned on each "
        f"group's last {width} training rows; groups with different training "
        "periods may pair residuals from different dates."
    )
    return frame, note


def _run_oos_reconciliation(request: "ReconcileRequest") -> ReconcileResult:
    """Reconcile a stored nested fit's forecasts on new data via ``reconcile(new_data=)``."""
    import warnings

    from py_reconcile import HierarchySpec

    new_data = _load_new_data(request.new_data_file_id)
    nested = _load_nested_fit(request.workflow_id, request.model_id)
    levels = request.hierarchy_spec.group_columns

    missing = [c for c in levels if c not in new_data.columns]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Group column(s) {missing} not found in data file "
            f"'{request.new_data_file_id}'. Columns: {list(new_data.columns)}",
        )
    group_col = nested.group_col
    if levels[-1] != group_col:
        raise HTTPException(
            status_code=400,
            detail=f"The last hierarchy level must be the nested fit's group column "
            f"'{group_col}', got '{levels[-1]}'.",
        )
    fitted = {str(g) for g in nested.group_fits}
    unfitted = sorted(set(new_data[group_col].astype(str)) - fitted)
    if unfitted:
        raise HTTPException(
            status_code=400,
            detail=f"New data has groups with no fitted model: {unfitted[:5]}. "
            f"Fitted groups: {sorted(fitted)[:10]}",
        )
    # Each bottom group must sit under exactly one parent path. Checking this
    # before building the hierarchy caps its size at the fitted-group count:
    # from_groups makes one bottom series per distinct level tuple and a dense
    # summing matrix, so many parent labels on one group would grow it
    # quadratically from an upload.
    paths = new_data[levels].astype(str).drop_duplicates()
    multi = paths[group_col][paths[group_col].duplicated()].unique().tolist()
    if multi:
        raise HTTPException(
            status_code=400,
            detail=f"Group(s) {sorted(multi)[:5]} appear under more than one parent in "
            f"{levels[:-1]}; each group must map to a single parent path.",
        )

    try:
        hierarchy = HierarchySpec.from_groups(
            new_data, levels=levels, total_name=request.hierarchy_spec.total_name
        )
        residuals = None
        notes: List[str] = []
        if request.method in _RESIDUAL_METHODS:
            # Only groups present in new_data are in the hierarchy; key each
            # one by its exact bottom name ("region/store") so no substring
            # match can bind a group to another series.
            bottom_of = {
                row[-1]: "/".join(row) for row in paths[list(levels)].itertuples(index=False)
            }
            frame, note = _oos_residual_frame(nested, bottom_of)
            if note:
                notes.append(note)
                logger.warning(note)
            if frame is not None:
                residuals = _hierarchy_residuals(frame, hierarchy, list(frame.columns))
        method = _build_method(request.method, request.method_params)
        with warnings.catch_warnings():
            # Only the in-sample notice (raised when new_data is None) is
            # silenced; every other warning still reaches the caller/log.
            warnings.filterwarnings(
                "ignore", message=_IN_SAMPLE_WARNING, category=UserWarning
            )
            result = nested.reconcile(hierarchy, method, new_data=new_data, residuals=residuals)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    names = [n for n in hierarchy.names if n in result.forecasts.columns]
    base = result.base_forecasts
    is_coherent = result.coherence_check()
    return ReconcileResult(
        method=request.method,
        is_coherent=is_coherent,
        coherence_score=1.0 if is_coherent else 0.0,
        reconciled_forecasts={n: result.forecasts[n].tolist() for n in names},
        base_forecasts={n: base[n].tolist() for n in names if n in base.columns},
        adjustment_magnitude={
            n: float(np.mean(np.abs(result.forecasts[n].values - base[n].values)))
            for n in names
            if n in base.columns
        },
        n_series=hierarchy.n_total,
        n_bottom=hierarchy.n_bottom,
        levels=list(hierarchy.levels),
        warnings=notes,
    )


@router.post("/reconcile", response_model=ReconcileResult)
async def run_reconciliation(request: ReconcileRequest) -> ReconcileResult:
    """
    Reconcile forecasts to satisfy hierarchical constraints.

    Takes workflow results with per-group forecasts and applies a
    reconciliation method to ensure children sum to parents at all levels.
    With ``new_data_file_id`` the stored nested fit forecasts the uploaded
    data and those out-of-sample forecasts are reconciled instead.
    """
    if request.method not in RECONCILE_METHODS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method '{request.method}'. Valid methods: {list(RECONCILE_METHODS.keys())}"
        )

    if request.new_data_file_id:
        return _run_oos_reconciliation(request)

    results = _load_results(request.workflow_id)
    forecasts_df = _extract_forecasts_df(results)

    try:
        result = _run_reconciliation(
            forecasts_df,
            request.hierarchy_spec,
            request.method,
            request.method_params,
            residuals_df=_aligned_residuals(results, forecasts_df),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    logger.info(
        f"Reconciled {result.n_series} series using {request.method} "
        f"(coherent={result.is_coherent})"
    )

    return result


@router.post("/compare", response_model=CompareReconcileResult)
async def compare_methods(request: CompareReconcileRequest) -> CompareReconcileResult:
    """
    Compare multiple reconciliation methods on the same forecasts.

    Returns side-by-side results with coherence checks and adjustment magnitudes.
    """
    for method in request.methods:
        if method not in RECONCILE_METHODS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid method '{method}'. Valid methods: {list(RECONCILE_METHODS.keys())}"
            )

    results = _load_results(request.workflow_id)
    forecasts_df = _extract_forecasts_df(results)
    residuals_df = _aligned_residuals(results, forecasts_df)

    method_results = {}
    failed: Dict[str, str] = {}
    for method_name in request.methods:
        try:
            result = _run_reconciliation(
                forecasts_df,
                request.hierarchy_spec,
                method_name,
                residuals_df=residuals_df,
            )
            method_results[method_name] = result
        except HTTPException:
            raise
        except Exception as e:
            logger.warning(f"Method '{method_name}' failed: {e}")
            failed[method_name] = str(e)

    # Compute summary
    total_adjustments = {
        method: sum(r.adjustment_magnitude.values())
        for method, r in method_results.items()
    }
    coherent_methods = [
        method for method, r in method_results.items() if r.is_coherent
    ]

    summary = {
        "methods_compared": list(method_results.keys()),
        "coherent_methods": coherent_methods,
        "total_adjustment": total_adjustments,
        "smallest_adjustment": min(
            total_adjustments, key=total_adjustments.get
        ) if total_adjustments else None,
        "largest_adjustment": max(
            total_adjustments, key=total_adjustments.get
        ) if total_adjustments else None,
    }

    logger.info(
        f"Compared {len(method_results)} reconciliation methods "
        f"({len(coherent_methods)} coherent)"
    )

    summary["failed"] = failed
    return CompareReconcileResult(
        methods=list(method_results.keys()),
        results=method_results,
        summary=summary,
        failed=failed,
    )


@router.get("/coherence/{workflow_id}", response_model=CoherenceResult)
async def check_coherence(
    workflow_id: str,
    group_columns: str = "region,store",
    total_name: str = "Total",
) -> CoherenceResult:
    """
    Check if existing forecasts satisfy hierarchical constraints.

    Tests whether children sum to parents at every level of the hierarchy
    without applying any reconciliation.
    """
    from py_reconcile import HierarchySpec

    results = _load_results(workflow_id)
    forecasts_df = _extract_forecasts_df(results)

    group_cols = [c.strip() for c in group_columns.split(",")]

    # Parse series names into group data
    series_names = list(forecasts_df.columns)
    group_data_rows = []
    for name in series_names:
        parts = name.split("/")
        if len(parts) == len(group_cols):
            row = {col: part for col, part in zip(group_cols, parts)}
            group_data_rows.append(row)

    if not group_data_rows:
        if len(group_cols) == 1:
            group_data_rows = [{group_cols[0]: name} for name in series_names]
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot parse series names into group columns {group_cols}."
            )

    group_df = pd.DataFrame(group_data_rows)
    hierarchy = HierarchySpec.from_groups(
        group_df, levels=group_cols, total_name=total_name
    )

    # Build full forecast DataFrame including aggregated series
    full_df = pd.DataFrame(index=forecasts_df.index)
    for col in forecasts_df.columns:
        if col in hierarchy.names:
            full_df[col] = forecasts_df[col].values
        for bname in hierarchy.bottom_names:
            if col == bname or col in bname:
                full_df[bname] = forecasts_df[col].values

    for i, name in enumerate(hierarchy.names):
        if name not in full_df.columns:
            s_row = hierarchy.S[i]
            val = np.zeros(len(forecasts_df))
            for j, bname in enumerate(hierarchy.bottom_names):
                if bname in full_df.columns and s_row[j] > 0:
                    val += s_row[j] * full_df[bname].values
            full_df[name] = val

    # Check coherence
    is_coherent = hierarchy.coherence_check(full_df)

    # Find violations
    violations = []
    if not is_coherent:
        y = np.array([full_df[name].values for name in hierarchy.names])
        y_bottom = y[hierarchy.n_total - hierarchy.n_bottom:]
        y_reconstructed = hierarchy.S @ y_bottom

        for i, name in enumerate(hierarchy.names):
            diff = np.max(np.abs(y[i] - y_reconstructed[i]))
            if diff > 1e-6:
                violations.append({
                    "series": name,
                    "max_discrepancy": float(diff),
                    "mean_discrepancy": float(np.mean(np.abs(y[i] - y_reconstructed[i]))),
                })

    coherence_score = 1.0 if is_coherent else (
        1.0 - len(violations) / hierarchy.n_total if hierarchy.n_total > 0 else 0.0
    )

    logger.info(
        f"Coherence check for {workflow_id}: {is_coherent} "
        f"({len(violations)} violations)"
    )

    return CoherenceResult(
        workflow_id=workflow_id,
        is_coherent=is_coherent,
        coherence_score=coherence_score,
        violations=violations,
        n_series=hierarchy.n_total,
        n_bottom=hierarchy.n_bottom,
        levels=list(hierarchy.levels),
    )
