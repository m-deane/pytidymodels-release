"""Feature Selection page routes.

Thin wrapper over ``services.feature_selection_service``; all logic lives there.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, Field

from config import settings
from services import feature_selection_service as service

router = APIRouter()

RUN_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"


class ParamInfo(BaseModel):
    name: str
    # int, float, bool, str, list, other, or an object kind the server builds
    # from an allowlist: estimator, cv, step, steps.
    kind: str
    default: Any = None
    required: bool
    # One line from the step's docstring, when it documents the parameter.
    description: Optional[str] = None
    # Allowed values of a string parameter, when the step states them.
    choices: Optional[List[str]] = None
    # Object kinds only: the allowlisted entries the value may name.
    options: Optional[List[Dict[str, Any]]] = None


class StepInfo(BaseModel):
    step: str
    group: str
    role: str
    needs_outcome: bool
    allowlist: bool
    runnable: bool
    not_runnable_reason: Optional[str] = None
    # True when the only thing the step lacks is a group column under Column roles.
    runnable_with_group_column: bool = False
    params: List[ParamInfo]
    heavy: bool


class HistogramInfo(BaseModel):
    edges: List[Optional[float]]
    counts: List[int]


class ColumnEda(BaseModel):
    name: str
    dtype: str
    role: str
    n_missing: int
    pct_missing: float
    n_unique: int
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    skew: Optional[float] = None
    histogram: Optional[HistogramInfo] = None


class CorrelationBlock(BaseModel):
    columns: List[str]
    matrix: List[List[Optional[float]]]


class VifRow(BaseModel):
    name: str
    vif: Optional[float] = None


class EdaResponse(BaseModel):
    rows: int
    # Groups in the group column, or null when no group column was given.
    n_groups: Optional[int] = None
    columns: List[ColumnEda]
    correlation: Optional[CorrelationBlock] = None
    vif: Optional[List[VifRow]] = None
    warnings: List[str]


class MethodSpec(BaseModel):
    step: str
    params: Dict[str, Any] = Field(default_factory=dict)


class RunRequest(BaseModel):
    file_id: str
    outcome: str
    methods: List[MethodSpec]
    date_column: Optional[str] = None
    group_column: Optional[str] = None
    # Worker processes that run methods at once: 1/None sequential, -1 all
    # cores, -2 all but one, N workers. Capped at the server's cores.
    n_jobs: Optional[int] = None
    # Leave-one-block-out folds for the per-column stability table; None = off.
    stability_folds: Optional[int] = Field(default=None, ge=2, le=10)
    # Client-chosen id of this run; POST /run/{run_id}/cancel stops it.
    run_id: Optional[str] = Field(default=None, pattern=RUN_ID_PATTERN)
    # Run every method on each group's own rows (needs group_column). The
    # response is then a PerGroupRunResponse.
    per_group: bool = False
    # Per-group only: groups with fewer usable rows are skipped, never pooled.
    min_group_rows: int = Field(default=service.DEFAULT_MIN_GROUP_ROWS, ge=1)
    # Per-group only: the groups to run (labels as GET /groups lists them); None = all.
    groups: Optional[List[str]] = None
    # Per-group only: methods that must keep a feature for it to count as kept
    # in a group (cross-group consensus). None = a majority of each group's
    # voting methods; a value above a group's voting methods is held to them.
    group_min_votes: Optional[int] = Field(default=None, ge=1, le=service.MAX_METHODS)


class MethodResult(BaseModel):
    step: str
    # "ok", "error" (the step raised or its process died), "skipped" (not
    # runnable from this page; ``error`` holds the reason) or "cancelled" (the
    # run was cancelled before the method finished).
    status: str
    error: Optional[str] = None
    kept: List[str]
    dropped: List[str]
    scores: Dict[str, Optional[float]]
    # What ``scores`` measures, as the step names it.
    score_label: Optional[str] = None
    # How to read a score: "higher" (larger speaks for the column), "lower"
    # (smaller does: p-values, ranks), "magnitude" (signed; size matters) or
    # None when the step does not order columns by it.
    score_direction: Optional[str] = None
    # One sentence for a method with no per-column score; None when it has scores.
    score_note: Optional[str] = None
    # Filter steps' tidy scores_ table: variable, score, rank, selected.
    score_table: Optional[List[Dict[str, Any]]] = None
    # The method selected nothing and kept every candidate as a fallback; its
    # kept columns cast no vote in consensus.
    kept_all_fallback: bool = False
    elapsed_seconds: float
    warnings: List[str]
    code: str


class ConsensusRow(BaseModel):
    column: str
    n_kept: int
    n_methods: int
    kept_by: List[str]


class StabilityRow(BaseModel):
    step: str
    column: str
    # Folds that finished ok for this method.
    n_folds: int
    # Folds in which the method kept the column.
    n_selected: int
    # n_selected / n_folds; None when no fold finished ok.
    frequency: Optional[float] = None


class RunResponse(BaseModel):
    file_id: str
    outcome: str
    n_rows_used: int
    candidate_columns: List[str]
    results: List[MethodResult]
    consensus: List[ConsensusRow]
    stability: Optional[List[StabilityRow]] = None
    # True when the run was cancelled; unfinished methods have status "cancelled".
    cancelled: bool = False
    # True when the run reached FEATURE_SELECTION_MAX_RUN_SECONDS and was stopped.
    timed_out: bool = False
    warnings: List[str]


class SkippedGroup(BaseModel):
    group: str
    # Usable rows the group has (after the run's row filters).
    n_rows: int
    reason: str


class GroupResult(BaseModel):
    group: str
    n_rows_used: int
    results: List[MethodResult]
    consensus: List[ConsensusRow]
    stability: Optional[List[StabilityRow]] = None
    # Why stability is missing for this group when folds were asked for.
    stability_note: Optional[str] = None
    # Ok methods of this group that made a selection (they vote).
    n_voting_methods: int = 0
    # Methods that must keep a feature for it to count as kept in this group.
    min_votes: int = 1


class CrossGroupRow(BaseModel):
    column: str
    # Groups that keep the column: kept there by at least that group's min_votes methods.
    n_groups_kept: int
    # Groups with at least one ok method.
    n_groups: int
    kept_in: List[str]


class PerGroupRunResponse(BaseModel):
    file_id: str
    outcome: str
    per_group: bool
    group_column: str
    min_group_rows: int
    # Rows used across the groups run.
    n_rows_used: int
    candidate_columns: List[str]
    groups_run: List[str]
    groups_skipped: List[SkippedGroup]
    groups: List[GroupResult]
    # The request's group_min_votes; null = a majority of each group's voting methods.
    group_min_votes: Optional[int] = None
    cross_group_consensus: List[CrossGroupRow]
    cancelled: bool = False
    timed_out: bool = False
    warnings: List[str]


class GroupCount(BaseModel):
    group: str
    n_rows: int


class GroupsResponse(BaseModel):
    group_column: str
    groups: List[GroupCount]
    # Rows (after the row filters) with no group value; a per-group run leaves them out.
    n_missing_group: int
    # FEATURE_SELECTION_MAX_PER_GROUP_TASKS, or null when the server sets no limit.
    max_tasks: Optional[int] = None


class CancelResponse(BaseModel):
    run_id: str
    cancelling: bool


class MethodProgress(BaseModel):
    step: str
    # Per-group runs only: the group this entry is for.
    group: Optional[str] = None
    # "pending", "running", "ok", "error", "cancelled" or "skipped".
    status: str
    # The method's full-data run plus one task per stability fold.
    tasks_total: int
    tasks_done: int
    # Seconds since the method's first task started (to its last end once finished); None before.
    seconds: Optional[float] = None


class RunStatusResponse(BaseModel):
    run_id: str
    # True once a cancel was asked for (or the server's run-time limit was reached).
    cancelling: bool
    elapsed_seconds: float
    tasks_total: int
    tasks_done: int
    tasks_running: int
    # Empty while the run is still loading its data and checking its methods.
    methods: List[MethodProgress]


def _raise_for(exc: service.FeatureSelectionError) -> None:
    raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.get("/steps", response_model=List[StepInfo])
def list_steps() -> List[StepInfo]:
    """Catalogue steps with introspected Recipe parameter schemas."""
    try:
        rows = service.list_feature_selection_steps()
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return [StepInfo(**row) for row in rows]


@router.get("/eda/{file_id}", response_model=EdaResponse)
def eda(
    file_id: str,
    group_column: Optional[str] = Query(default=None),
    outcome: Optional[str] = Query(default=None),
    date_column: Optional[str] = Query(default=None),
) -> EdaResponse:
    """Column profile, correlation matrix and VIF over every row of an uploaded dataset.

    VIF leaves out the outcome and date column when they are given.
    """
    try:
        report = service.build_eda_report(
            file_id, group_column=group_column, outcome=outcome, date_column=date_column
        )
    except service.FeatureSelectionError as exc:
        _raise_for(exc)
    return EdaResponse(**report)


@router.get("/groups/{file_id}", response_model=GroupsResponse)
def list_groups(
    file_id: str,
    group_column: str = Query(...),
    outcome: Optional[str] = Query(default=None),
    date_column: Optional[str] = Query(default=None),
) -> GroupsResponse:
    """Groups of a column with the rows a run would use in each (for the per-group picker)."""
    try:
        report = service.list_groups(
            file_id,
            group_column=group_column,
            outcome=outcome,
            date_column=date_column,
            max_tasks=settings.FEATURE_SELECTION_MAX_PER_GROUP_TASKS or None,
        )
    except service.FeatureSelectionError as exc:
        _raise_for(exc)
    return GroupsResponse(**report)


@router.post("/run", response_model=Union[RunResponse, PerGroupRunResponse])
def run(request: RunRequest) -> Union[RunResponse, PerGroupRunResponse]:
    """Run each selected method in its own process and return consensus.

    No row cap, and by default no deadline: the route is exempt from the app's
    request timeout (see ``main.py``), so a long run returns its results. A run
    sent with a ``run_id`` can be stopped through ``POST /run/{run_id}/cancel``.
    An operator can set ``FEATURE_SELECTION_MAX_RUN_SECONDS`` to stop any run
    at that age; the response then has ``timed_out=True``.

    With ``per_group=true`` (a group column is required, else 422) each method
    runs on each group's own rows and the response is a ``PerGroupRunResponse``.
    A pooled run's response is unchanged.
    """
    if request.per_group and not request.group_column:
        raise HTTPException(status_code=422, detail="per_group needs a group column")
    if not service._RUN_SLOTS.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail=(
                "Two feature-selection runs are still in progress on this server. "
                "A run can be cancelled from the page that started it."
            ),
        )
    registered = False
    try:
        cancel = None
        if request.run_id is not None:
            cancel = service.register_run(request.run_id)
            registered = True
        report = service.run_feature_selection(
            file_id=request.file_id,
            outcome=request.outcome,
            methods=[m.model_dump() for m in request.methods],
            date_column=request.date_column,
            group_column=request.group_column,
            n_jobs=request.n_jobs,
            stability_folds=request.stability_folds,
            cancel=cancel,
            max_seconds=settings.FEATURE_SELECTION_MAX_RUN_SECONDS or None,
            max_per_group_tasks=settings.FEATURE_SELECTION_MAX_PER_GROUP_TASKS or None,
            per_group=request.per_group,
            min_group_rows=request.min_group_rows,
            groups=request.groups,
            group_min_votes=request.group_min_votes,
            progress=service.run_progress(request.run_id) if registered else None,
        )
    except service.FeatureSelectionError as exc:
        _raise_for(exc)
    finally:
        if registered:
            service.unregister_run(request.run_id)
        service._RUN_SLOTS.release()
    if report.get("per_group"):
        return PerGroupRunResponse(**report)
    return RunResponse(**report)


@router.post("/run/{run_id}/cancel", response_model=CancelResponse)
def cancel_run(run_id: str = Path(pattern=RUN_ID_PATTERN)) -> CancelResponse:
    """Cancel a run in flight. The run's own request returns its partial results."""
    if not service.cancel_run(run_id):
        raise HTTPException(
            status_code=404, detail="No feature-selection run in progress with this id."
        )
    return CancelResponse(run_id=run_id, cancelling=True)


@router.get("/run/{run_id}/status", response_model=RunStatusResponse)
def run_status(run_id: str = Path(pattern=RUN_ID_PATTERN)) -> RunStatusResponse:
    """Progress of a run in flight: task counts and each method's state as it finishes.

    Only a run sent with a ``run_id`` has a status, and only while its own
    request is still open; the results themselves come back on that request.
    """
    status = service.run_status(run_id)
    if status is None:
        raise HTTPException(
            status_code=404, detail="No feature-selection run in progress with this id."
        )
    return RunStatusResponse(**status)
