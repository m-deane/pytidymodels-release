"""
Workflow routes for workflow execution and management.
"""

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from typing import List, Dict, Any, Optional, Union, Literal
from pydantic import BaseModel, Field, field_validator
import uuid
import asyncio
import json
import logging
import threading
import time
from collections import OrderedDict
from datetime import datetime

import pandas as pd
from fastapi import Request
from config import settings
from py_workflows.economic_constraints import check_sign_consistency, validate_expected_signs
from py_workflows.parallel_utils import get_n_workers
from services.postprocessor_payload import postprocessor_kwargs
from services.workflow_executor import execute_workflow_sync, WorkflowCancelled
from services.metric_registry import (
    is_rankable_metric,
    validate_metrics,
    get_all_metrics,
    normalize_metric_name,
)
from api.validation import validate_safe_id

# Import rate limiter from main app
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)

router = APIRouter()
logger = logging.getLogger(__name__)


# H-P4-5: Infrastructure-failure markers — these indicate the thread pool
# collapsed or a worker was killed, not a per-workflow modelling problem.
_INFRA_ERROR_MARKERS = (
    "cannot schedule new futures after shutdown",
    "executor shutdown",
    "BrokenExecutor",
    "BrokenProcessPool",
    "BrokenPipeError",
)


def _is_infra_error(err: Any) -> bool:
    """Return True if a workflow_errors entry describes an infra-class
    failure (thread-pool exhaustion, killed worker, etc.)."""
    if not isinstance(err, dict):
        return False
    msg = str(err.get("error", ""))
    return any(m in msg for m in _INFRA_ERROR_MARKERS)


def classify_workflow_status(
    workflow_errors: List[Dict[str, Any]],
    n_stats_rows: int,
) -> Dict[str, Any]:
    """Decide whether a workflow run should be flagged as ``completed`` or
    ``failed`` based on the error list and output volume.

    Rules (H-P4-5):

    - ANY infrastructure failure (pool shutdown / broken executor) →
      mark the whole job ``failed``.
    - No stats produced AND at least one error → ``failed`` (the run
      produced nothing usable).
    - Otherwise → ``completed``. Per-workflow errors still surface via
      ``/errors`` endpoint.
    """
    errors = workflow_errors or []
    infra = [e for e in errors if _is_infra_error(e)]
    n_err = len(errors)

    if infra or (n_err > 0 and n_stats_rows == 0):
        summary_msgs = "; ".join(str(e.get("error", "")) for e in errors[:3] if isinstance(e, dict))
        return {
            "status": "failed",
            "error_summary": (
                f"Workflow execution failed ({n_err} errored): " f"{summary_msgs[:500]}"
            ),
            "infra_failure_count": len(infra),
            "total_errors": n_err,
        }
    return {
        "status": "completed",
        "error_summary": None,
        "infra_failure_count": 0,
        "total_errors": n_err,
    }


class RecipeStep(BaseModel):
    type: str
    columns: Dict[str, Any]
    params: Dict[str, Any]


class RecipeConfig(BaseModel):
    name: str
    formula: str
    steps: List[RecipeStep]


class ParamValue(BaseModel):
    type: str  # "fixed" or "tune"
    value: Optional[Any] = None
    range: Optional[List[float]] = None
    scale: Optional[str] = None


class ModelConfig(BaseModel):
    name: str
    model_type: str
    engine: str
    params: Dict[str, Any]


class CVConfig(BaseModel):
    type: str  # "time_series_cv", "vfold_cv", etc.
    initial: Optional[Union[int, str]] = 100  # int (rows) or str ("2 years", "6 months")
    assess: Optional[Union[int, str]] = 30
    skip: Optional[Union[int, str]] = 0
    slices: Optional[int] = 5
    cumulative: Optional[bool] = False
    v: Optional[int] = 10
    # Ultrareview DASH-CV-PARAMS: advertised FE controls must survive Pydantic
    # and reach _create_cv_splits. `strata` is a column name (or None); the FE
    # may send boolean true meaning "stratify on the target".
    repeats: Optional[int] = 1
    strata: Optional[Union[str, bool]] = None
    lag: Optional[Union[int, str]] = 0
    prop: Optional[float] = 0.8
    # C8: CV-metrics opt-in flags honoured by the executor's should_run_cv_metrics
    # gate (workflow_executor.py:281-299). The frontend sends `enabled: true` on a
    # walk-forward-only run so validation happens even without tunable params;
    # without being declared here, Pydantic silently stripped it on model_dump()
    # and the gate never saw the opt-in (CLAUDE.md's cv.enabled path was dead over
    # the wire). None = "not specified" (the gate's neither-True-nor-False middle
    # ground); True forces CV metrics, False hard-disables them.
    enabled: Optional[bool] = None
    include_cv_metrics: Optional[bool] = None


class TuningConfig(BaseModel):
    method: str  # "tune_grid", "tune_bayes", etc.
    grid_levels: Optional[int] = 5
    max_iterations: Optional[int] = 50
    race_burn_in: Optional[int] = 4
    race_confidence: Optional[float] = 0.05
    race_min_margin: Optional[float] = 0.05
    sim_anneal_restart: Optional[bool] = True
    sim_anneal_cooling: Optional[float] = 0.9
    genetic_population_size: Optional[int] = 50
    genetic_crossover_rate: Optional[float] = 0.8
    genetic_mutation_rate: Optional[float] = 0.1
    genetic_elite_count: Optional[int] = 2
    genetic_selection: Optional[str] = "tournament"
    genetic_crossover: Optional[str] = "uniform"
    # Expert knobs (py_tune BayesControl / SimAnnealControl / GeneticControl).
    # None = not set by the user: tune_dispatch.build_*_control keeps the
    # library default. Ranges mirror the Control dataclasses' __post_init__.
    bayes_n_initial: Optional[int] = Field(default=None, ge=1)
    bayes_acquisition: Optional[Literal["ei", "pi", "ucb"]] = None
    bayes_kappa: Optional[float] = Field(default=None, gt=0)
    bayes_xi: Optional[float] = Field(default=None, ge=0)
    bayes_no_improve: Optional[int] = Field(default=None, ge=1)
    sim_anneal_restart_after: Optional[int] = Field(default=None, ge=1)
    sim_anneal_initial_temp: Optional[float] = Field(default=None, gt=0)
    sim_anneal_cooling_schedule: Optional[Literal["exponential", "linear", "logarithmic"]] = None
    genetic_no_improve: Optional[int] = Field(default=None, ge=1)
    genetic_tournament_size: Optional[int] = Field(default=None, ge=1)
    genetic_blend_alpha: Optional[float] = Field(default=None, ge=0)
    genetic_mutation_scale: Optional[float] = Field(default=None, gt=0)
    max_grid_size: Optional[int] = 0
    enforce_max_grid_size: Optional[bool] = False


class MetricsConfig(BaseModel):
    primary: str
    all: List[str]


class ExecutionConfig(BaseModel):
    n_jobs: int = 4
    random_seed: int = 42
    save_intermediate: bool = False
    generate_shap: bool = True
    conformal_intervals: bool = False
    # WC-02: these execution options are sent by the frontend
    # (workflowExecutionService.ts) and read back by the executor
    # (conformal_method/_resolve_conformal_alphas, verbose, suppress_warnings,
    # show_progress, strict_recipe_steps). Undeclared, Pydantic silently strips
    # them on model_dump(), so the user's conformal alpha/method and fit
    # verbosity selections reverted to library defaults regardless of the UI.
    # Defaults mirror the executor fallbacks.
    conformal_alpha: float = 0.05
    conformal_alphas: Optional[List[float]] = None
    conformal_method: str = "auto"
    verbose: bool = True
    suppress_warnings: bool = False
    show_progress: bool = False
    strict_recipe_steps: bool = True


class WorkflowSetConfig(BaseModel):
    mode: str  # "cross" or "individual"
    fit_mode: str  # "standard", "nested", "global"
    group_column: Optional[str] = None
    # WC-01: these advanced nested/grouped-fit options are sent by the frontend
    # (workflowExecutionService.ts) and read back by the executor
    # (per_group_prep/min_group_size/flatten_folds/pre_prep_recipes). Without
    # being declared here, Pydantic silently strips them on model_dump(), so a
    # user enabling per-group recipe prep (or raising min_group_size) was
    # silently downgraded to library defaults.
    # POLICY (2026-06-04): per_group_prep defaults TRUE — each group gets its
    # recipe prepped independently so per-group statistics (normalization,
    # selection, etc.) never bleed across series. Trades some speed for
    # correctness/isolation; users can still disable it via the UI toggle.
    per_group_prep: bool = True
    pre_prep_recipes: bool = False
    min_group_size: int = 30
    flatten_folds: bool = False
    allow_pooled_fallback: bool = False


class DateWindowConfig(BaseModel):
    """Optional row filter applied before the train/test split.

    Absent (or every cut left off) leaves the uploaded rows unchanged.
    """

    date_column: Optional[str] = None
    group_column: Optional[str] = None
    start: Optional[str] = None
    end: Optional[str] = None
    trim_to_common_start: bool = False


class NaNHandlingConfig(BaseModel):
    """NaN-target handling config collected by the Data page.

    C3: the frontend sends nan_handling {enabled, strategy, target_column,
    date_column} (workflowExecutionService.ts convertToAPIConfig). WorkflowConfig
    previously declared no such field and no extra='allow', so Pydantic stripped
    it on model_dump() and the executor's _apply_nan_handling (which reads
    self.config.get("nan_handling")) always no-op'd — users choosing
    truncate/drop strategies silently got only the unconditional NaN-target
    safety net. The field name `nan_handling` is a fixed contract with the
    executor. Defaults mirror the executor fallbacks (disabled / strategy=none).
    """

    enabled: bool = False
    strategy: Optional[str] = None
    target_column: Optional[str] = None
    date_column: Optional[str] = None


class PostprocessorConfig(BaseModel):
    """Clip, round, threshold, calibration, and equivocal buffer."""

    clip_lower: Optional[float] = None
    clip_upper: Optional[float] = None
    round: Optional[int] = None
    threshold: Optional[float] = None
    positive_class: Optional[str] = None
    negative_class: Optional[str] = None
    calibrate: Optional[str] = None
    calibration_prop: Optional[float] = None
    buffer: Optional[float] = None


# Largest builder snapshot a run may carry (characters of JSON).
MAX_BUILDER_STATE_CHARS = 262_144


class WorkflowConfig(BaseModel):
    """Complete workflow configuration."""

    data_file_id: str
    # The data file's name as the dashboard shows it. Stored with the run so
    # the run history can name a file that has no sidecar (an unsaved upload,
    # an example card's copy). Display only; never used to find the file.
    data_file_name: Optional[str] = Field(default=None, max_length=255)
    column_roles: Dict[str, Any]
    split_config: Dict[str, Any]
    recipes: List[RecipeConfig]
    models: List[ModelConfig]
    workflow_set: WorkflowSetConfig
    tuning: TuningConfig
    cv: CVConfig
    metrics: MetricsConfig
    execution: ExecutionConfig
    nan_handling: Optional[NaNHandlingConfig] = None
    # R11: variable → expected sign (-1, 0, 1). Empty means unset.
    expected_signs: Dict[str, int] = Field(default_factory=dict)
    # R16: clip, round, and threshold. Omitted or all-null means unset.
    postprocessor: Optional[PostprocessorConfig] = None
    date_window: Optional[DateWindowConfig] = None
    as_of: Optional[Dict[str, Any]] = None
    # The dashboard builder's own state when the run was submitted. The server
    # never reads it: it is stored with the run and handed back so "Load
    # settings into builder" restores exactly what the user had. Bounded,
    # because it is client-chosen data kept on disk.
    builder_state: Optional[Dict[str, Any]] = None

    @field_validator("data_file_name")
    @classmethod
    def _plain_file_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = " ".join(value.split())
        return text or None

    @field_validator("builder_state")
    @classmethod
    def _bound_builder_state(cls, value: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if value is None:
            return None
        try:
            size = len(json.dumps(value))
        except (TypeError, ValueError):
            raise ValueError("builder_state must be plain JSON data")
        if size > MAX_BUILDER_STATE_CHARS:
            raise ValueError(
                f"builder_state is too large ({size} characters; the limit is "
                f"{MAX_BUILDER_STATE_CHARS})"
            )
        return value


class SignCheckCoefficient(BaseModel):
    """One fitted coefficient the sign check compares with an expected sign."""

    variable: str
    coefficient: Optional[float] = None


class SignCheckRequest(BaseModel):
    """Coefficients plus the expected-sign map declared at fit time."""

    expected_signs: Dict[str, int]
    coefficients: List[SignCheckCoefficient] = Field(default_factory=list)


class SignCheckRow(BaseModel):
    """One row of ``check_sign_consistency``."""

    variable: str
    expected_sign: int
    estimate: Optional[float] = None
    consistent: bool


class SignCheckResponse(BaseModel):
    """Library sign report for the posted coefficients."""

    rows: List[SignCheckRow]
    n_violations: int


class _SignCheckFit:
    """Adapter so ``check_sign_consistency`` can read a posted coefficient table."""

    def __init__(self, signs: Dict[str, int], coefficients: pd.DataFrame) -> None:
        self.expected_signs = signs
        self._coefficients = coefficients

    def extract_outputs(self):
        empty = pd.DataFrame()
        return empty, self._coefficients, empty


class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "running", "completed", "failed", "cancelled"
    progress: float  # 0-100
    current_workflow: Optional[str] = None
    current_fold: Optional[int] = None
    total_folds: Optional[int] = None
    elapsed_seconds: Optional[float] = None
    estimated_remaining_seconds: Optional[float] = None
    error: Optional[str] = None


class JobResponse(BaseModel):
    job_id: str
    status: str


class RuntimeEstimate(BaseModel):
    total_workflows: int
    total_folds: int
    grid_size: int
    estimated_minutes: float
    warning: Optional[str] = None


class ValidationResult(BaseModel):
    valid: bool
    errors: List[str]
    warnings: List[str]


class SavedWorkflow(BaseModel):
    """Saved workflow metadata."""

    id: str
    name: str
    config: WorkflowConfig
    created_at: str
    updated_at: str


class SaveWorkflowRequest(BaseModel):
    """Request to save a workflow."""

    name: str
    config: WorkflowConfig


# ---------------------------------------------------------------------------
# Job storage — in-memory OrderedDict backed by a JSON sidecar file
# (F-069). The JSON file lives in RESULTS_DIR so jobs survive process
# restarts and don't 404 across uvicorn workers (single-machine only).
#
# M7: bound the store so a long-lived dev server doesn't grow without limit.
# Oldest jobs are evicted once MAX size is exceeded (LRU on insert) and jobs
# older than the TTL are dropped opportunistically. A lock keeps this safe
# enough for the threaded dev server.
# ---------------------------------------------------------------------------
_MAX_JOBS = 200
_JOB_TTL_SECONDS = getattr(settings, "RESULTS_CACHE_TTL", 3600)
_JOBS_FILE = settings.RESULTS_DIR / "_jobs.json"
_jobs_lock = threading.Lock()
_job_subscribers: Dict[str, List[WebSocket]] = {}

# Keys that are transient / not JSON-serialisable — strip before persisting.
_TRANSIENT_KEYS = frozenset({"_created_monotonic", "cancel_event"})


def _load_jobs_from_disk() -> "OrderedDict[str, Dict[str, Any]]":
    """Load persisted job state from the JSON sidecar file.

    Returns an empty OrderedDict if the file doesn't exist or is corrupt.
    Jobs that were still 'running' or 'pending' when the process died are
    marked 'failed' (they won't resume).
    """
    jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    if not _JOBS_FILE.exists():
        return jobs
    try:
        with open(_JOBS_FILE, "r") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return jobs
        for jid, job in raw.items():
            if not isinstance(job, dict):
                continue
            # Mark orphaned running/pending jobs as failed — the worker
            # that was executing them is gone.
            if job.get("status") in ("running", "pending"):
                job["status"] = "failed"
                job["error"] = "Server restarted while job was in progress"
                job["completed_at"] = datetime.utcnow().isoformat()
            jobs[jid] = job
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not load persisted jobs from %s: %s", _JOBS_FILE, exc)
    return jobs


def _persist_jobs() -> None:
    """Write current job state to the JSON sidecar file.

    Must be called under ``_jobs_lock``.  Strips transient keys and
    silently ignores write errors (non-critical for the hot path).
    """
    try:
        serialisable = OrderedDict()
        for jid, job in _jobs.items():
            serialisable[jid] = {k: v for k, v in job.items() if k not in _TRANSIENT_KEYS}
        tmp = _JOBS_FILE.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(serialisable, f, indent=2, default=str)
        tmp.replace(_JOBS_FILE)  # atomic on POSIX
    except OSError as exc:
        logger.warning("Could not persist jobs to %s: %s", _JOBS_FILE, exc)


# Load on import so existing jobs survive restarts.
_jobs: "OrderedDict[str, Dict[str, Any]]" = _load_jobs_from_disk()


def _evict_stale_jobs() -> None:
    """Drop jobs past the TTL, then enforce the max-size cap (oldest first).

    Only rewrites the JSON sidecar when an eviction actually mutated the
    store. The common path (nothing stale, store below the cap) does no
    write, so a POST /run no longer pays for two redundant full-file
    serialisations (this eviction pass + the new-job insert).
    """
    now = time.time()
    with _jobs_lock:
        changed = False
        # TTL eviction based on creation monotonic-ish wall time.
        stale = [
            jid
            for jid, job in _jobs.items()
            if (now - job.get("_created_monotonic", now)) > _JOB_TTL_SECONDS
        ]
        for jid in stale:
            _jobs.pop(jid, None)
            _job_subscribers.pop(jid, None)
            changed = True
        # Size cap: evict oldest so that, after the caller inserts one more
        # job, the store holds at most _MAX_JOBS entries.
        while len(_jobs) >= _MAX_JOBS:
            old_id, _ = _jobs.popitem(last=False)
            _job_subscribers.pop(old_id, None)
            changed = True
        if changed:
            _persist_jobs()


def _cv_pass_would_run(workflow: "WorkflowConfig") -> bool:
    """Mirror the executor's CV-pass gating (should_run_cv_metrics) for the
    /validate pre-flight, so an impossible CV config is a blocking *error*
    only when the run would actually construct the CV splits."""
    from services.workflow_executor import should_run_cv_metrics

    has_tunables = any(
        isinstance(p, dict) and p.get("type") == "tune"
        for model in workflow.models
        for p in model.params.values()
    )
    return should_run_cv_metrics(
        workflow.cv.model_dump(),
        has_tunable_params=has_tunables,
        tuning_method=workflow.tuning.method,
    )


def _cv_row_requirement(workflow: "WorkflowConfig", df) -> Optional[tuple]:
    """Compute the minimum rows time_series_cv needs for ONE fold.

    Mirrors py_rsample.time_series_cv: a split requires
    ``initial + lag + assess`` rows (the dashboard never sends ``lag``, so 0).
    Period strings ("12 months") are converted to rows with the same
    ``parse_period`` helper the CV itself uses, against the actual data.

    Returns ``(required_rows, n_rows, initial_rows, assess_rows)`` or ``None``
    when the requirement cannot be computed (no data loaded, no usable date
    column for period strings, unparseable period, ...). Returning ``None``
    skips the pre-flight rather than risking a false positive.
    """
    if df is None or len(df) < 2:
        return None

    import pandas as pd
    from py_rsample.period_parser import parse_period

    initial = workflow.cv.initial
    assess = workflow.cv.assess
    n_rows = len(df)

    needs_dates = isinstance(initial, str) or isinstance(assess, str)
    data_for_parse = df
    date_col = None
    if needs_dates:
        date_col = (workflow.column_roles or {}).get("date")
        if not date_col or date_col not in df.columns:
            # Fall back to the executor's auto-detection: first datetime column.
            date_col = next(
                (c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])),
                None,
            )
        if date_col is None:
            return None
        dates = pd.to_datetime(df[date_col], errors="coerce")
        if dates.isna().all():
            return None
        data_for_parse = pd.DataFrame(
            {date_col: dates.dropna().sort_values().reset_index(drop=True)}
        )
        if len(data_for_parse) < 2:
            return None

    try:
        initial_rows = parse_period(initial, data_for_parse, date_col)
        assess_rows = parse_period(assess, data_for_parse, date_col)
    except (ValueError, TypeError):
        return None

    required = initial_rows + assess_rows  # lag is always 0 from the dashboard
    return required, n_rows, initial_rows, assess_rows


@router.post("/sign-check", response_model=SignCheckResponse)
async def sign_check(request: SignCheckRequest) -> SignCheckResponse:
    """Compare posted linear coefficients with expected signs.

    Uses ``py_workflows.economic_constraints.check_sign_consistency``. A sign
    outside -1, 0, 1 is rejected before the comparison.
    """
    try:
        signs = validate_expected_signs(request.expected_signs)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    frame = pd.DataFrame(
        [{"variable": row.variable, "coefficient": row.coefficient} for row in request.coefficients]
    )
    report = check_sign_consistency(_SignCheckFit(signs, frame))
    rows: List[SignCheckRow] = []
    for record in report.to_dict("records"):
        estimate = record.get("estimate")
        if estimate is None or (isinstance(estimate, float) and pd.isna(estimate)):
            estimate = None
        else:
            estimate = float(estimate)
        rows.append(
            SignCheckRow(
                variable=str(record["variable"]),
                expected_sign=int(record["expected_sign"]),
                estimate=estimate,
                consistent=bool(record["consistent"]),
            )
        )
    return SignCheckResponse(
        rows=rows,
        n_violations=sum(1 for row in rows if not row.consistent),
    )


@router.post("/validate", response_model=ValidationResult)
async def validate_workflow(workflow: WorkflowConfig) -> ValidationResult:
    """Validate complete workflow configuration."""
    errors = []
    warnings = []
    df = None  # kept for the CV row-requirement pre-flight below

    # Validate column roles against actual data
    try:
        # Import _get_data from data routes
        from api.routes.data import _get_data

        # Get the actual data
        df = _get_data(workflow.data_file_id)
        actual_columns = set(df.columns)

        # Extract column roles
        column_roles = workflow.column_roles
        target = column_roles.get("target") or column_roles.get("outcome")
        predictors = column_roles.get("predictors", [])
        date_col = column_roles.get("date")
        group_col = column_roles.get("group")

        # Validate target column
        if not target:
            errors.append("Target column is required")
        elif target not in actual_columns:
            errors.append(
                f"Target column '{target}' not found in data. "
                f"Available columns: {sorted(actual_columns)}"
            )

        # Validate predictor columns
        # Empty predictors is OK when recipes use dot notation (~ .) — the executor expands it
        uses_dot_notation = any(
            "~" in (r.formula or "") and "." in (r.formula or "").split("~", 1)[-1]
            for r in workflow.recipes
        )
        if not predictors and not uses_dot_notation:
            errors.append("At least one predictor column is required")
        elif predictors:
            missing_predictors = [p for p in predictors if p not in actual_columns]
            if missing_predictors:
                errors.append(
                    f"Predictor columns not found in data: {missing_predictors}. "
                    f"Available columns: {sorted(actual_columns)}"
                )

        # Validate date column (if specified)
        if date_col:
            if date_col not in actual_columns:
                errors.append(
                    f"Date column '{date_col}' not found in data. "
                    f"Available columns: {sorted(actual_columns)}"
                )
        elif workflow.cv.type == "time_series_cv":
            warnings.append(
                "Time series CV selected but no date column specified. "
                "Ensure data is pre-sorted chronologically."
            )

        # A model that needs a date column cannot be fitted on data that has
        # none: the role is unset (or names a missing column) and no column was
        # read as a date for the run to pick up. Say so here, before the run.
        has_date = bool(date_col and date_col in actual_columns) or any(
            pd.api.types.is_datetime64_any_dtype(df[col]) for col in df.columns
        )
        if not has_date:
            from services.model_requirements import date_required_message, needs_date_column

            for model in workflow.models:
                if needs_date_column(model.model_type, model.engine):
                    errors.append(date_required_message(model.name or model.model_type))

        # Repeated observation dates with no as-of snapshot: every revision
        # (or every series, without a group column) is fitted as its own row.
        from services.as_of import normalize_as_of, repeated_dates_without_as_of

        try:
            as_of_spec = normalize_as_of(workflow.as_of)
        except ValueError:
            as_of_spec = {}  # a bad spec fails the run on its own terms
        if as_of_spec is None:
            repeated = repeated_dates_without_as_of(
                df, date_col, group_col, list(column_roles.get("exclude") or [])
            )
            if repeated:
                warnings.append(repeated)

        # Validate group column (if specified)
        if group_col:
            if group_col not in actual_columns:
                errors.append(
                    f"Group column '{group_col}' not found in data. "
                    f"Available columns: {sorted(actual_columns)}"
                )
        elif workflow.workflow_set.fit_mode in ["nested", "global"]:
            warnings.append(
                f"Fit mode '{workflow.workflow_set.fit_mode}' selected but no group column specified. "
                "Group column is required for nested/global modeling."
            )

        # A global or standard fit runs the recipe on the stacked panel. The
        # executor computes lags, differences and rolling windows within each
        # series there (apply_panel_group_by); say so before the run.
        from services.executor.recipe_build import panel_group_by_notes, stacked_panel_group

        panel_group = stacked_panel_group(group_col, workflow.workflow_set.fit_mode, actual_columns)
        if panel_group:
            warnings.extend(panel_group_by_notes(workflow.recipes, panel_group))

        # Check for duplicate column assignments
        all_assigned_cols = []
        if target:
            all_assigned_cols.append(("target", target))
        for p in predictors:
            all_assigned_cols.append(("predictor", p))
        if date_col:
            all_assigned_cols.append(("date", date_col))
        if group_col:
            all_assigned_cols.append(("group", group_col))

        # Find duplicates
        column_roles_map = {}
        for role, col in all_assigned_cols:
            if col not in column_roles_map:
                column_roles_map[col] = []
            column_roles_map[col].append(role)

        duplicates = {col: roles for col, roles in column_roles_map.items() if len(roles) > 1}
        if duplicates:
            for col, roles in duplicates.items():
                errors.append(
                    f"Column '{col}' assigned to multiple roles: {', '.join(roles)}. "
                    "Each column can only have one role."
                )

        # Warn if target is in predictors (edge case - should be caught by duplicate check)
        if target and target in predictors:
            errors.append(
                f"Target column '{target}' cannot also be a predictor. "
                "Remove it from predictors list."
            )

    except HTTPException as e:
        errors.append(f"Data file error: {e.detail}")
    except Exception as e:
        errors.append(f"Error validating column roles: {str(e)}")

    # Validate recipes
    if not workflow.recipes:
        errors.append("At least one recipe is required")

    # Validate models
    if not workflow.models:
        errors.append("At least one model is required")

    # Validate CV config
    if workflow.cv.type == "time_series_cv":
        # CV values can be int (row count) or str (period like "2 years")
        if isinstance(workflow.cv.initial, int) and workflow.cv.initial < 10:
            warnings.append("Initial training window may be too small")
        if isinstance(workflow.cv.assess, int) and (
            not workflow.cv.assess or workflow.cv.assess < 1
        ):
            errors.append("Assessment window must be at least 1")

        # H6 (ultra review 2026-06-10, 04 U2): pre-flight the CV row
        # requirement against the actual dataset so "Not enough data to
        # create any splits" surfaces here, at config time, instead of as a
        # truncated runtime failure toast.
        requirement = _cv_row_requirement(workflow, df)
        if requirement is not None:
            required, n_rows, initial_rows, assess_rows = requirement
            if n_rows < required:
                msg = (
                    f"Time-series CV cannot create any folds with this dataset: "
                    f"it needs at least {required} rows "
                    f"(initial window {initial_rows} + assessment window {assess_rows}), "
                    f"but the dataset has {n_rows} rows. "
                    f"Reduce the initial/assessment windows or disable cross-validation."
                )
                if _cv_pass_would_run(workflow):
                    errors.append(msg)
                else:
                    # CV is configured but the executor's CV pass is gated off
                    # (no tunables / fit_resamples / explicit enable) — the run
                    # would still succeed, so warn instead of blocking.
                    warnings.append(msg)

    # Validate tuning (accept both short and full names)
    valid_methods = [
        "tune_grid",
        "tune_bayes",
        "tune_race_anova",
        "tune_race_win_loss",
        "tune_sim_anneal",
        "tune_random",
        "tune_genetic",
        "fit_resamples",
        "none",
        # Short forms from frontend
        "grid",
        "bayes",
        "race_anova",
        "race_win_loss",
        "sim_anneal",
        "random",
        "genetic",
    ]
    if workflow.tuning.method not in valid_methods:
        errors.append(f"Invalid tuning method. Valid options: {valid_methods}")

    # Validate metrics using metric registry
    all_metric_names = workflow.metrics.all + [workflow.metrics.primary]
    canonical_names, metric_errors = validate_metrics(all_metric_names)
    errors.extend(metric_errors)

    # Normalize primary metric to canonical form
    primary_canonical = normalize_metric_name(workflow.metrics.primary)
    if not primary_canonical:
        errors.append(f"Invalid primary metric: {workflow.metrics.primary}")
    elif not is_rankable_metric(primary_canonical):
        errors.append(
            f"Primary metric {workflow.metrics.primary!r} is a diagnostic test "
            "(a test statistic and a p-value), not a score, so it cannot rank models. "
            "Keep it under 'all' to display it and choose a loss such as rmse as primary."
        )

    return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


# ---------------------------------------------------------------------------
# Runtime-estimate cost model (quick win #10).
#
# The old model used a flat 5s/fit regardless of model type, ignored SHAP,
# and assumed near-linear parallelism. Time-series models (ARIMA/Prophet/...)
# are an order of magnitude slower than a plain sklearn linear fit, and under
# the GIL extra workers buy almost nothing for heavy-numpy/TS models. The
# tiers below are deterministic, dependency-light heuristics — rough by
# design, but no longer off by 10-30x for TS-heavy sets.
# ---------------------------------------------------------------------------

# Time-series model types (raw-path, statsmodels/statsforecast/prophet-backed).
_TS_MODEL_TYPES = frozenset(
    {
        "arima_reg",
        "prophet_reg",
        "neural_prophet_reg",
        "seasonal_reg",
        "exp_smoothing",
        "tbats_reg",
        "theta_reg",
        "auto_theta",
        "auto_ces",
        "varmax_reg",
        "stl_reg",
        "croston_reg",
        "arima_boost",
        "prophet_boost",
        "stl_boost",
        "ets_boost",
        "gam_boost",
        "hybrid_model",
        "adam_reg",
        "dynamic_reg",
        "garch_reg",
        "markov_switch_reg",
        "unobs_comp_reg",
        "neural_forecast_reg",
        "nnetar_reg",
        "vecm_reg",
        "garch_multivariate_reg",
        "stoch_vol_reg",
        "arfima_reg",
        "dynamic_factor_reg",
        "temporal_hierarchy",
    }
)

# Boosting / forest ensembles: heavier than linear, lighter than TS.
_ENSEMBLE_MODEL_TYPES = frozenset(
    {
        "boost_tree",
        "rand_forest",
        "bag_tree",
        "extra_trees",
        "rule_fit",
        "causal_forest",
    }
)

# Per-tier base seconds for a single model fit on a ~5k-row dataset.
_TS_BASE_SECONDS = 30.0
_ENSEMBLE_BASE_SECONDS = 10.0
_DEFAULT_BASE_SECONDS = 4.0

# Additive SHAP cost (seconds) per fit for a non-TS, SHAP-capable model.
_SHAP_SURCHARGE_SECONDS = 3.0


def _is_ts_model(model_type: str) -> bool:
    """Classify a model_type as a (slow) time-series model."""
    return (model_type or "") in _TS_MODEL_TYPES


def _base_seconds_for_model(model_type: str) -> float:
    """Per-fit base seconds for a model_type, with a sensible default.

    Tiers: time-series ~30s, boosting/forest ~10s, everything else ~4s.
    Unknown types fall through to the default (sklearn-style) tier.
    """
    mt = model_type or ""
    if mt in _TS_MODEL_TYPES:
        return _TS_BASE_SECONDS
    if mt in _ENSEMBLE_MODEL_TYPES:
        return _ENSEMBLE_BASE_SECONDS
    return _DEFAULT_BASE_SECONDS


@router.post("/estimate", response_model=RuntimeEstimate)
async def estimate_runtime(workflow: WorkflowConfig) -> RuntimeEstimate:
    """Estimate workflow runtime.

    The estimate is intentionally rough since actual runtime depends heavily
    on dataset size, model complexity, and hardware.  The calculation:

      per_fit  = sum(base_seconds(model) [+ shap surcharge]) over models
      base     = per_fit * total_folds * grid_size * len(recipes)
      seconds  = base / effective_workers * OVERHEAD_FACTOR

    Base seconds are now per-model-type tiers (time-series ~30s, boosting/forest
    ~10s, everything else ~4s) instead of a flat 5s, because raw-path TS models
    (ARIMA/Prophet/...) are an order of magnitude slower than a plain sklearn
    linear fit.

    SHAP adds a per-fit surcharge for non-TS, SHAP-capable models when
    ``execution.generate_shap`` is set (TS raw-path engines don't support SHAP,
    so they're excluded).

    Parallelism: divide by the worker count from the same rules as
    ``get_n_workers`` (``0`` and ``1`` are sequential, ``-1`` is every core,
    ``-2`` is every core but one) and apply a 1.3x overhead factor for process
    startup, serialisation, and contention. For TS-dominated sets the GIL and
    heavy native code mean extra workers barely help, so effective_workers is
    then capped at 2.
    """
    n_recipes = len(workflow.recipes)
    total_workflows = n_recipes * len(workflow.models)
    total_folds = workflow.cv.slices or workflow.cv.v or 5

    generate_shap = bool(workflow.execution.generate_shap)

    # Per-model grid factor + summed per-fit base seconds (model-type aware).
    grid_size = 1
    per_fit_seconds = 0.0
    ts_model_count = 0
    has_tunables = False
    for model in workflow.models:
        model_type = model.model_type
        if _is_ts_model(model_type):
            ts_model_count += 1

        tunable_params = sum(
            1 for v in model.params.values() if isinstance(v, dict) and v.get("type") == "tune"
        )
        if tunable_params > 0:
            has_tunables = True
            grid_size *= workflow.tuning.grid_levels or 5

        fit_cost = _base_seconds_for_model(model_type)
        # SHAP only runs on non-TS, sklearn-style models (raw-path TS engines
        # raise NotImplementedError on explain), so only surcharge those.
        if generate_shap and not _is_ts_model(model_type):
            fit_cost += _SHAP_SURCHARGE_SECONDS
        per_fit_seconds += fit_cost

    # base_seconds = (sum of per-fit costs across models)
    #                * folds * grid_size * recipes.
    # per_fit_seconds already sums one fit per model, so multiply by the
    # remaining replication factors (recipes x folds x grid).
    base_seconds = per_fit_seconds * n_recipes * total_folds * grid_size

    # Same worker rules as loky (0 and 1 sequential; -1 all cores; -2 all but one).
    effective_workers = get_n_workers(workflow.execution.n_jobs)

    # GIL-aware cap: a TS-dominated set gets almost no speedup from extra
    # workers (native single-threaded fits + GIL), so cap effective workers.
    total_models = len(workflow.models)
    if total_models > 0 and ts_model_count * 2 > total_models:
        effective_workers = min(2, effective_workers)

    # Apply parallelism overhead factor (process startup, serialization, GIL)
    OVERHEAD_FACTOR = 1.3
    effective_seconds = (base_seconds / effective_workers) * OVERHEAD_FACTOR

    estimated_minutes = effective_seconds / 60

    # Loud warning when tuning is on: grid x folds x groups blows up fast.
    warning: Optional[str] = None
    if grid_size > 1 and has_tunables:
        warning = (
            f"Tuning is enabled (grid size {grid_size}). Total fits scale "
            f"multiplicatively as grid x folds x workflows "
            f"(~{grid_size} x {total_folds} x {total_workflows}), and when "
            f"fitting grouped/nested data this multiplies again per group. "
            f"Real runtime can be many minutes to hours — this estimate is a "
            f"rough lower bound."
        )

    return RuntimeEstimate(
        total_workflows=total_workflows,
        total_folds=total_folds,
        grid_size=grid_size,
        estimated_minutes=round(estimated_minutes, 1),
        warning=warning,
    )


def _validate_postprocessor(workflow: WorkflowConfig) -> None:
    """Reject a clip, round, or threshold the library will not apply."""
    raw = workflow.postprocessor.model_dump() if workflow.postprocessor is not None else None
    try:
        postprocessor_kwargs(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if raw and (raw.get("threshold") is not None or raw.get("buffer") is not None):
        # Classification fits report class labels in ``fitted``; the displayed
        # table has no numeric score to threshold, so the option would be a
        # silent no-op. Reject it instead of pretending it was applied.
        for model in workflow.models or []:
            model_type = str(getattr(model, "model_type", "")).lower()
            params = getattr(model, "params", None) or {}
            family = str(params.get("family", "")).lower()
            mode = str(params.get("mode") or getattr(model, "mode", "") or "").lower()
            if (
                model_type in _CLASSIFICATION_MODEL_TYPES
                or (model_type == "glm" and family == "binomial")
                or mode == "classification"
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The postprocessor threshold/buffer applies to a numeric score and is "
                        f"not supported for classification model '{model_type}' (its fitted "
                        "values are class labels). Remove threshold/buffer, or use a "
                        "regression model."
                    ),
                )


# Models whose default mode is classification (py_parsnip), plus any model the
# config puts in classification mode via ``mode`` (checked above).
_CLASSIFICATION_MODEL_TYPES = frozenset(
    {"logistic_reg", "logistic_bayes", "naive_bayes", "discrim_linear", "discrim_quad"}
)


def _validate_workflow_formulas(workflow: WorkflowConfig) -> None:
    """Validate every recipe formula against the dataset columns before the
    config reaches the executor / formulaic's ``mold``.

    formulaic evaluates RHS terms as Python, so an unvalidated user formula is
    a code-execution vector (C4). We reject anything that isn't a plain
    column/operator formula via ``py_hardhat.formula_safety.validate_formula``.

    Raises:
        HTTPException: 400 if a formula references unknown columns or contains
            a forbidden construct.
    """
    from py_hardhat.formula_safety import validate_formula

    # Resolve the dataset columns so formulas can be checked against them.
    allowed_columns: List[str] = []
    try:
        from api.routes.data import _get_data

        df = _get_data(workflow.data_file_id)
        allowed_columns = [str(c) for c in df.columns]
    except HTTPException:
        # If the data file is missing the run will fail downstream with a clear
        # error; don't mask that or emit confusing column errors. Skip
        # validation — the formula never reaches mold() without data.
        return
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug(f"Could not load columns for formula validation: {exc}")
        return

    for recipe in workflow.recipes or []:
        formula = getattr(recipe, "formula", None)
        if not formula:
            continue
        try:
            validate_formula(formula, allowed_columns)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid formula in recipe '{recipe.name}': {exc}",
            )


@router.post("/run", response_model=JobResponse)
@limiter.limit(settings.RATE_LIMIT_EXECUTE)
async def run_workflow(request: Request, workflow: WorkflowConfig) -> JobResponse:
    """Start workflow execution. Returns job_id."""
    _validate_postprocessor(workflow)
    # Reject unsafe formula strings before they ever reach mold()/the executor.
    _validate_workflow_formulas(workflow)

    job_id = str(uuid.uuid4())

    # M7: evict stale/overflow jobs before adding a new one.
    _evict_stale_jobs()

    # Initialize job
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "pending",
            "progress": 0,
            "workflow": workflow.model_dump(),
            "created_at": datetime.utcnow().isoformat(),
            "_created_monotonic": time.time(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "results": None,
            # Ultrareview CANCEL-SOFT: cooperative cancellation token checked
            # at executor progress checkpoints (does not pre-empt native C code).
            "cancel_event": threading.Event(),
        }
        _persist_jobs()

    # Start execution in background using dedicated thread pool.
    # Imported here: this module is loaded while main is still importing
    # routes, so a module-level `from main import ...` is circular.
    from main import active_workflow_pool

    pool = active_workflow_pool(request.app)
    asyncio.create_task(_execute_workflow(job_id, workflow, pool))

    return JobResponse(job_id=job_id, status="pending")


@router.get("/status/{job_id}", response_model=JobStatus)
async def get_status(job_id: str) -> JobStatus:
    """Get job execution status."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    job = _jobs[job_id]

    # F-067: mark running jobs as failed if they exceed JOB_TIMEOUT.
    # This catches edge cases where the asyncio timeout didn't fire
    # (e.g. the coroutine was abandoned without cancellation).
    # JOB_TIMEOUT <= 0 disables this cap entirely (the default) so jobs run
    # for as long as they need.
    if (
        settings.JOB_TIMEOUT
        and settings.JOB_TIMEOUT > 0
        and job["status"] in ("pending", "running")
    ):
        created = job.get("_created_monotonic", 0)
        if created and (time.time() - created) > settings.JOB_TIMEOUT:
            with _jobs_lock:
                job["status"] = "failed"
                job["error"] = f"Job exceeded the {settings.JOB_TIMEOUT}s server timeout"
                job["completed_at"] = datetime.utcnow().isoformat()
                _persist_jobs()

    return JobStatus(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        current_workflow=job.get("current_workflow"),
        current_fold=job.get("current_fold"),
        total_folds=job.get("total_folds"),
        elapsed_seconds=job.get("elapsed_seconds"),
        estimated_remaining_seconds=job.get("estimated_remaining_seconds"),
        error=job.get("error"),
    )


@router.delete("/cancel/{job_id}")
async def cancel_job(job_id: str) -> dict:
    """Cancel running job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    job = _jobs[job_id]
    if job["status"] not in ["pending", "running"]:
        raise HTTPException(
            status_code=400, detail=f"Cannot cancel job with status: {job['status']}"
        )

    with _jobs_lock:
        job["status"] = "cancelled"
        job["completed_at"] = datetime.utcnow().isoformat()
        cancel_event = job.get("cancel_event")
        if cancel_event is not None:
            cancel_event.set()
        _persist_jobs()

    # Notify subscribers
    await _notify_subscribers(job_id, {"type": "cancelled"})

    return {"status": "cancelled", "job_id": job_id}


@router.websocket("/progress/{job_id}")
async def workflow_progress(websocket: WebSocket, job_id: str):
    """WebSocket for real-time progress updates."""
    await websocket.accept()

    if job_id not in _job_subscribers:
        _job_subscribers[job_id] = []
    _job_subscribers[job_id].append(websocket)

    try:
        # Send current status immediately
        if job_id in _jobs:
            job = _jobs[job_id]
            await websocket.send_json(
                {
                    "type": "status",
                    "status": job["status"],
                    "progress": job["progress"],
                }
            )

        # Keep connection open and listen for close
        while True:
            try:
                await asyncio.wait_for(websocket.receive_text(), timeout=30)
            except asyncio.TimeoutError:
                # Send heartbeat
                await websocket.send_json({"type": "heartbeat"})
    except WebSocketDisconnect:
        pass
    finally:
        if job_id in _job_subscribers:
            _job_subscribers[job_id].remove(websocket)


async def _notify_subscribers(job_id: str, message: dict):
    """Notify all WebSocket subscribers of a job."""
    if job_id not in _job_subscribers:
        return

    disconnected = []
    for ws in _job_subscribers[job_id]:
        try:
            await ws.send_json(message)
        except Exception as e:
            logger.debug(f"WebSocket send failed for job {job_id}: {e}")
            disconnected.append(ws)

    # Clean up disconnected sockets
    for ws in disconnected:
        _job_subscribers[job_id].remove(ws)


async def _execute_workflow(job_id: str, workflow: WorkflowConfig, pool=None):
    """Execute workflow using py-tidymodels."""
    job = _jobs[job_id]
    with _jobs_lock:
        # M2 (ultra review 2026-06-10, 04 B1): a cancel can land between
        # /run and this task starting — never resurrect a cancelled job.
        if job["status"] == "cancelled":
            logger.info("Workflow %s was cancelled before execution started", job_id)
            return
        job["status"] = "running"
        job["started_at"] = datetime.utcnow().isoformat()
        _persist_jobs()

    total_workflows = len(workflow.recipes) * len(workflow.models)

    # C9: representative label for the workflow_start / workflow_complete WS
    # messages. The run executes as one batched executor call (no per-workflow
    # hook is reachable from this route without touching the executor), so a
    # single start/complete pair is emitted for the batch. A single-workflow run
    # gets the concrete "<recipe>_<model_type>" name; a batch gets a count label.
    first_recipe = workflow.recipes[0].name if workflow.recipes else "workflow"
    first_model = workflow.models[0].model_type if workflow.models else "model"
    workflow_label = (
        f"{first_recipe}_{first_model}" if total_workflows == 1 else f"{total_workflows} workflows"
    )

    try:
        # Get data file path — validate ID to prevent path traversal (H-D1)
        data_file_id = validate_safe_id(workflow.data_file_id, "data_file_id")
        data_path = settings.UPLOAD_DIR / f"{data_file_id}.csv"

        # Check for parquet
        if not data_path.exists():
            data_path = settings.UPLOAD_DIR / f"{data_file_id}.parquet"

        # If file doesn't exist, check the data cache (for sample datasets)
        if not data_path.exists():
            from api.routes.data import _data_cache

            if data_file_id in _data_cache:
                # Save cached data to disk for the executor
                data_path = settings.UPLOAD_DIR / f"{data_file_id}.csv"
                _data_cache[data_file_id].to_csv(data_path, index=False)
            else:
                raise FileNotFoundError(f"Data file not found: {data_file_id}")

        # Capture the running event loop before entering the thread pool so the
        # progress callback can safely schedule async notifications via
        # run_coroutine_threadsafe (asyncio.get_event_loop / create_task do not
        # work correctly from background threads in Python 3.10+).
        loop = asyncio.get_running_loop()

        def progress_callback(progress: float, message: str):
            job["progress"] = progress
            job["current_workflow"] = message
            try:
                asyncio.run_coroutine_threadsafe(
                    _notify_subscribers(
                        job_id,
                        {
                            "type": "progress",
                            "progress": progress,
                            "message": message,
                        },
                    ),
                    loop,
                )
            except Exception as e:
                logger.debug(f"Could not send progress notification: {e}")

        cancel_event = job.get("cancel_event")

        def cancel_check() -> bool:
            if cancel_event is not None and cancel_event.is_set():
                return True
            return job.get("status") == "cancelled"

        # C9(a): the frontend's onWorkflowStart reads data.workflow/index/total
        # (apiClient.ts) and computes 20 + (index/total)*70 for the progress bar.
        # Sending only {type,total} left workflow/index undefined → NaN progress
        # on this tick. Include workflow + index (0 at start) so the tick is a
        # real number.
        await _notify_subscribers(
            job_id,
            {
                "type": "workflow_start",
                "workflow": workflow_label,
                "index": 0,
                "total": total_workflows,
            },
        )

        # Run workflow execution in thread pool (CPU-bound).
        # WORKFLOW_TIMEOUT caps execution; 0 (the default) disables the cap so
        # long-running workflows are never killed mid-run.
        executor_future = loop.run_in_executor(
            pool,  # dedicated pool; None = default executor
            execute_workflow_sync,
            str(data_path),
            workflow.model_dump(),
            settings.RESULTS_DIR,
            job_id,
            progress_callback,
            cancel_check,
        )
        if settings.WORKFLOW_TIMEOUT and settings.WORKFLOW_TIMEOUT > 0:
            try:
                results = await asyncio.wait_for(executor_future, timeout=settings.WORKFLOW_TIMEOUT)
            except asyncio.TimeoutError:
                raise TimeoutError(
                    f"Workflow execution exceeded the {settings.WORKFLOW_TIMEOUT}s timeout"
                )
        else:
            # No timeout configured — await to completion regardless of duration.
            results = await executor_future

        # H-P4-5: inspect results.workflow_errors. If ALL workflows errored
        # (particularly with a thread-pool shutdown, which is an infra
        # failure, not a per-workflow problem), mark the whole job as
        # failed. Otherwise keep "completed" with the per-workflow errors
        # surfaced via /errors.
        workflow_errors = results.get("workflow_errors", []) or []
        total_workflows_ran = max(total_workflows, 1)

        n_errored = len(workflow_errors)
        model_stats = results.get("model_stats", [])
        n_stats_rows = len(results.get("stats", []))

        status_decision = classify_workflow_status(
            workflow_errors,
            n_stats_rows,
        )

        # M2 (ultra review 2026-06-10, 04 B1): the user may have cancelled the
        # job while the executor thread was running (cancel only flips the
        # status dict — compute is not interrupted). A cancelled job must STAY
        # cancelled; never overwrite the terminal state with completed/failed.
        with _jobs_lock:
            if job["status"] == "cancelled":
                logger.info(
                    "Workflow %s finished after cancellation — keeping 'cancelled' status",
                    job_id,
                )
                _persist_jobs()
                return

            if status_decision["status"] == "failed":
                job["status"] = "failed"
                job["error"] = status_decision["error_summary"]
                logger.warning(
                    "Workflow %s marked failed (infra=%d, total_err=%d, stats=%d)",
                    job_id,
                    status_decision["infra_failure_count"],
                    n_errored,
                    n_stats_rows,
                )
            else:
                job["status"] = "completed"

            job["progress"] = 100
            job["completed_at"] = datetime.utcnow().isoformat()
            job["results_path"] = str(settings.RESULTS_DIR / f"{job_id}.json")

        # Count unique models from model_stats (primary results source)
        unique_models = set()
        for stat in model_stats:
            wflow_id = stat.get("wflow_id", "")
            if wflow_id:
                unique_models.add(wflow_id)

        job["results_summary"] = {
            "n_outputs": len(results.get("outputs", [])),
            "n_coefficients": len(results.get("coefficients", [])),
            "n_stats": n_stats_rows,
            "n_model_stats": len(model_stats),
            "n_models_trained": len(unique_models),
            "n_workflow_errors": n_errored,
            "metadata": results.get("metadata", {}),
        }

        # Persist terminal state to disk (F-069).
        with _jobs_lock:
            _persist_jobs()

        # C9(b): emit workflow_complete as the batch finishes. The frontend has
        # long had a workflow_complete case (apiClient.ts) that was dead because
        # the backend never sent this message. Mirror the workflow_start shape
        # (workflow/index/total). Sent before the terminal `completed` message
        # below, which resolves the client promise and may tear down the socket.
        # Only on success — a failed run is reported via the `error` message.
        if job["status"] == "completed":
            await _notify_subscribers(
                job_id,
                {
                    "type": "workflow_complete",
                    "workflow": workflow_label,
                    "index": total_workflows,
                    "total": total_workflows,
                },
            )

        notify_type = "completed" if job["status"] == "completed" else "error"
        notify_payload = {
            "type": notify_type,
            "progress": 100,
            "summary": job["results_summary"],
        }
        if notify_type == "error":
            notify_payload["error"] = job.get("error")
        await _notify_subscribers(job_id, notify_payload)

        if job["status"] == "completed":
            logger.info(f"Workflow {job_id} completed successfully")

    except WorkflowCancelled as e:
        logger.info("Workflow %s cancelled cooperatively: %s", job_id, e)
        with _jobs_lock:
            job["status"] = "cancelled"
            job["completed_at"] = datetime.utcnow().isoformat()
            job["error"] = None
            cancel_event = job.get("cancel_event")
            if cancel_event is not None:
                cancel_event.set()
            _persist_jobs()
        await _notify_subscribers(job_id, {"type": "cancelled"})

    except Exception as e:
        logger.error(f"Workflow {job_id} failed: {e}")
        # M2: a job the user cancelled stays 'cancelled' even if the
        # still-running executor subsequently raises.
        with _jobs_lock:
            if job["status"] == "cancelled":
                logger.info(
                    "Workflow %s raised after cancellation — keeping 'cancelled' status",
                    job_id,
                )
                return
            job["status"] = "failed"
            job["error"] = str(e)
            job["completed_at"] = datetime.utcnow().isoformat()
            _persist_jobs()

        await _notify_subscribers(
            job_id,
            {
                "type": "error",
                "error": str(e),
            },
        )


@router.get("/metrics")
async def get_metrics() -> dict:
    """
    Get all available metrics with their aliases and metadata.

    Returns:
        Dictionary with:
        - metrics: List of metric metadata (name, aliases, description, minimize, category)
        - examples: Example usage for common aliases
    """
    metrics_list = get_all_metrics()

    return {
        "metrics": metrics_list,
        "examples": {
            "r_squared": "Use 'r_squared', 'rsq', 'r2', or 'R²' - all map to the same metric",
            "rmse": "Use 'rmse', 'RMSE', or 'root_mean_squared_error'",
            "mae": "Use 'mae', 'MAE', or 'mean_absolute_error'",
        },
        "note": "All metric names are case-insensitive and support multiple aliases",
    }


@router.post("/save", response_model=SavedWorkflow)
async def save_workflow(request: SaveWorkflowRequest) -> SavedWorkflow:
    """Save workflow configuration to disk."""
    try:
        workflow_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        saved_workflow = SavedWorkflow(
            id=workflow_id,
            name=request.name,
            config=request.config,
            created_at=timestamp,
            updated_at=timestamp,
        )

        # Save to disk
        workflow_path = settings.WORKFLOWS_DIR / f"{workflow_id}.json"
        with open(workflow_path, "w") as f:
            json.dump(saved_workflow.model_dump(), f, indent=2, default=str)

        logger.info(f"Saved workflow {workflow_id}: {request.name}")
        return saved_workflow

    except Exception as e:
        logger.error(f"Failed to save workflow: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save workflow: {str(e)}")


@router.get("/list", response_model=List[SavedWorkflow])
async def list_workflows() -> List[SavedWorkflow]:
    """List all saved workflow configurations from disk."""
    try:
        workflows = []

        # Read all JSON files from workflows directory
        if settings.WORKFLOWS_DIR.exists():
            for workflow_file in settings.WORKFLOWS_DIR.glob("*.json"):
                try:
                    with open(workflow_file, "r") as f:
                        data = json.load(f)
                        workflows.append(SavedWorkflow(**data))
                except Exception as e:
                    logger.warning(f"Failed to load workflow {workflow_file}: {e}")
                    continue

        # Sort by updated_at descending (most recent first)
        workflows.sort(key=lambda w: w.updated_at, reverse=True)

        logger.debug(f"Listed {len(workflows)} saved workflows")
        return workflows

    except Exception as e:
        logger.error(f"Failed to list workflows: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list workflows: {str(e)}")


@router.get("/get/{workflow_id}", response_model=SavedWorkflow)
async def get_workflow(workflow_id: str) -> SavedWorkflow:
    """Retrieve a single saved workflow by ID."""
    try:
        workflow_path = settings.WORKFLOWS_DIR / f"{workflow_id}.json"

        if not workflow_path.exists():
            raise HTTPException(status_code=404, detail=f"Workflow not found: {workflow_id}")

        with open(workflow_path, "r") as f:
            data = json.load(f)

        logger.debug(f"Retrieved workflow {workflow_id}")
        return SavedWorkflow(**data)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get workflow {workflow_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get workflow: {str(e)}")


@router.delete("/delete/{workflow_id}")
async def delete_workflow(workflow_id: str) -> dict:
    """Delete a saved workflow by ID."""
    try:
        workflow_path = settings.WORKFLOWS_DIR / f"{workflow_id}.json"

        if not workflow_path.exists():
            raise HTTPException(status_code=404, detail=f"Workflow not found: {workflow_id}")

        # Remove the file
        workflow_path.unlink()

        logger.info(f"Deleted workflow {workflow_id}")
        return {"status": "deleted", "workflow_id": workflow_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete workflow {workflow_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete workflow: {str(e)}")


@router.put("/update/{workflow_id}", response_model=SavedWorkflow)
async def update_workflow(workflow_id: str, request: SaveWorkflowRequest) -> SavedWorkflow:
    """Update an existing saved workflow."""
    try:
        workflow_path = settings.WORKFLOWS_DIR / f"{workflow_id}.json"

        if not workflow_path.exists():
            raise HTTPException(status_code=404, detail=f"Workflow not found: {workflow_id}")

        # Load existing workflow to get created_at
        with open(workflow_path, "r") as f:
            existing_data = json.load(f)

        # Create updated workflow
        updated_workflow = SavedWorkflow(
            id=workflow_id,
            name=request.name,
            config=request.config,
            created_at=existing_data["created_at"],
            updated_at=datetime.utcnow().isoformat(),
        )

        # Save back to disk
        with open(workflow_path, "w") as f:
            json.dump(updated_workflow.model_dump(), f, indent=2, default=str)

        logger.info(f"Updated workflow {workflow_id}: {request.name}")
        return updated_workflow

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to update workflow {workflow_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to update workflow: {str(e)}")
