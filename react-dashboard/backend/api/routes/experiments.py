"""Run history for the Experiments tab: past runs listed from ``RESULTS_DIR``.

No tracking service is involved: a run is a ``<job_id>.json`` result file the
dashboard wrote, and its row comes from that file (see
``services/run_history.py`` for how a listing avoids re-reading the files).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ValidationError

from api.validation import validate_path_within_directory, validate_safe_id
from config import settings
from services import run_history

logger = logging.getLogger(__name__)

router = APIRouter()

DEFAULT_LIMIT = 25
MAX_LIMIT = 100


class RunSummary(BaseModel):
    job_id: str
    # When the run's results were written (UTC, ISO 8601).
    ran_at: str
    # The upload the run read, when the run recorded it.
    data_file_id: Optional[str] = None
    data_file_name: Optional[str] = None
    # Model types of the run, and how many models (workflows) it fitted.
    models: List[str]
    n_models: int
    primary_metric: str
    # "run": the metric the run was configured with. "default": the run did
    # not record one, so it is summarised on RMSE.
    primary_metric_source: str
    # Best model's score on the primary metric; null when the run has no
    # holdout or cross-validation score for it.
    primary_value: Optional[float] = None
    primary_split: Optional[str] = None
    # "model": the model's own score. "mean_of_groups": mean over its groups.
    primary_scope: Optional[str] = None
    best_model: Optional[str] = None
    status: str
    fit_mode: Optional[str] = None
    tuning_method: Optional[str] = None
    # The name the user gave the run; null until they give one.
    name: Optional[str] = None
    # The outcome column, for runs that stored their configuration.
    outcome: Optional[str] = None


class RunListResponse(BaseModel):
    runs: List[RunSummary]
    # Unfiltered: result files in the store. With a search, a filter or a sort
    # other than time: the runs that match.
    total: int
    # Result files in the store, whatever the search or filter.
    stored: int = 0
    limit: int
    offset: int
    # Files of this page left out: unreadable (corrupt or truncated), not a
    # run result (no outputs and stats lists), or named with an id the API
    # does not accept.
    skipped: int
    has_more: bool


def _load_for_summary(result_path: Path) -> Dict[str, Any]:
    """Parse a result file the way ``GET /api/results/{job_id}`` does."""
    from api.routes.results import _normalize_stats_tables, _parse_results_file

    results = _parse_results_file(result_path)
    if isinstance(results, dict):
        _normalize_stats_tables(results)
    return results


def _job_record(job_id: str) -> Optional[Dict[str, Any]]:
    """The job store's record of a run, while the store still holds it."""
    from api.routes import workflow as workflow_routes

    with workflow_routes._jobs_lock:
        job = workflow_routes._jobs.get(job_id)
        return dict(job) if isinstance(job, dict) else None


def _data_file(summary: Dict[str, Any], job: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """The run's upload id and its file name.

    The name is the upload's sidecar name while it has one (a rename shows),
    else the name the run recorded when it was submitted: an unsaved upload
    or an example card's copy has no sidecar.
    """
    recorded = summary.get("data_file_name")
    submitted = job.get("workflow") if job else None
    if not (isinstance(recorded, str) and recorded) and isinstance(submitted, dict):
        recorded = submitted.get("data_file_name")
    recorded = recorded if isinstance(recorded, str) and recorded else None
    file_id: Optional[str] = None
    stored = summary.get("data_file")
    if isinstance(stored, str) and stored:
        file_id = Path(stored).stem
    elif job and isinstance(job.get("workflow"), dict):
        candidate = job["workflow"].get("data_file_id")
        file_id = candidate if isinstance(candidate, str) and candidate else None
    if file_id is None:
        return {"data_file_id": None, "data_file_name": None}

    name: Optional[str] = None
    try:
        from api.routes.data import _read_metadata

        validate_safe_id(file_id, "data_file_id")
        meta = _read_metadata(file_id)
        if isinstance(meta, dict):
            name = meta.get("original_filename") or meta.get("name")
    except (HTTPException, OSError, ValueError):
        name = None
    if not (isinstance(name, str) and name):
        name = recorded
    return {"data_file_id": file_id, "data_file_name": name}


def _run_row(entry_name: str, results_dir: Path) -> Optional[Dict[str, Any]]:
    """The listing row of one result file, or None when it cannot be listed.

    None covers a file that cannot be read, that is not a run result, whose
    name is not a valid job id, or whose summary does not fit ``RunSummary``.
    """
    job_id = entry_name[: -len(".json")]
    try:
        validate_safe_id(job_id, "job_id")
        result_path = validate_path_within_directory(results_dir / entry_name, results_dir)
    except HTTPException:
        return None

    job = _job_record(job_id)
    configured = None
    if job and isinstance(job.get("workflow"), dict):
        configured = (job["workflow"].get("metrics") or {}).get("primary")
    summary = run_history.run_summary(
        job_id,
        result_path,
        results_dir,
        load=_load_for_summary,
        primary_metric=configured if isinstance(configured, str) else None,
    )
    if summary is None:
        return None

    # The job store knows a run that was cancelled, or marked failed after
    # its results were saved; the result file alone does not.
    if job and job.get("status") in ("failed", "cancelled"):
        summary["status"] = job["status"]
    summary.update(_data_file(summary, job))
    summary.pop("data_file", None)
    summary["name"] = run_history.read_run_name(results_dir, job_id)
    # A summary from a malformed file (or a cached one from before a fix)
    # must not fail the whole page: leave it out and count it.
    try:
        return RunSummary(**summary).model_dump()
    except ValidationError:
        logger.warning("Run %s has a summary the listing cannot show; skipped", job_id)
        return None


_FILTER_VALUE = r"^[a-z_]{1,40}$"


@router.get("/runs", response_model=RunListResponse)
def list_runs(
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT, description="Runs per page."),
    offset: int = Query(0, ge=0, description="Runs to skip."),
    q: Optional[str] = Query(
        None, max_length=100, description="Text to find in a run's name, data file or models."
    ),
    status: Optional[str] = Query(None, pattern=_FILTER_VALUE, description="Keep one status."),
    fit_mode: Optional[str] = Query(None, pattern=_FILTER_VALUE, description="Keep one fit mode."),
    sort: Literal["ran_at", "name", "data_file", "n_models", "primary_value", "status"] = Query(
        "ran_at", description="Column to order by."
    ),
    order: Literal["asc", "desc"] = Query("desc", description="Ascending or descending."),
) -> RunListResponse:
    """List stored runs one page at a time, newest first unless ``sort`` says otherwise.

    With no search, filter or sort, at most ``limit`` (never more than 100)
    result files are looked at per request. A search, a filter or a sort by
    another column needs every run's summary; a result file is parsed only the
    first time it is summarised, so this is one small file per run afterwards.
    A file that cannot be listed (see ``_run_row``) is left out and counted in
    ``skipped``; it never fails the request.
    """
    results_dir = settings.RESULTS_DIR
    entries = run_history.result_files(results_dir)
    stored = len(entries)
    text = (q or "").strip()

    if not text and not status and not fit_mode and sort == "ran_at":
        ordered = entries if order == "desc" else list(reversed(entries))
        page = ordered[offset : offset + limit]
        rows = [_run_row(entry.name, results_dir) for entry in page]
        runs = [RunSummary(**row) for row in rows if row is not None]
        return RunListResponse(
            runs=runs,
            total=stored,
            stored=stored,
            limit=limit,
            offset=offset,
            skipped=len(rows) - len(runs),
            has_more=offset + len(page) < stored,
        )

    rows = [_run_row(entry.name, results_dir) for entry in entries]
    listed = [row for row in rows if row is not None]
    matched = [
        row
        for row in listed
        if run_history.run_matches(row, q=text, status=status, fit_mode=fit_mode)
    ]
    matched = run_history.sort_runs(matched, sort, descending=order == "desc")
    page_rows = matched[offset : offset + limit]
    return RunListResponse(
        runs=[RunSummary(**row) for row in page_rows],
        total=len(matched),
        stored=stored,
        limit=limit,
        offset=offset,
        skipped=len(rows) - len(listed),
        has_more=offset + len(page_rows) < len(matched),
    )


def _stored_run(job_id: str) -> Path:
    """The result file of ``job_id``; 400 for a bad id, 404 when there is none."""
    job_id = validate_safe_id(job_id, "job_id")
    results_dir = settings.RESULTS_DIR
    path = validate_path_within_directory(results_dir / f"{job_id}.json", results_dir)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This run is no longer stored.")
    return path


def _row_or_404(job_id: str) -> Dict[str, Any]:
    path = _stored_run(job_id)
    row = _run_row(path.name, settings.RESULTS_DIR)
    if row is None:
        raise HTTPException(status_code=404, detail="This run's results could not be read.")
    return row


@router.get("/runs/{job_id}", response_model=RunSummary)
def get_run(job_id: str) -> RunSummary:
    """One stored run's listing row (its name, data file, models and score)."""
    return RunSummary(**_row_or_404(job_id))


class RunNameRequest(BaseModel):
    # Longer than the stored limit so the user gets the plain message below
    # rather than a schema error; still bounded.
    name: str = Field(..., max_length=400)


class RunNameResponse(BaseModel):
    job_id: str
    name: Optional[str] = None


@router.put("/runs/{job_id}/name", response_model=RunNameResponse)
def rename_run(job_id: str, body: RunNameRequest) -> RunNameResponse:
    """Give a stored run a name, or clear it with an empty name."""
    path = _stored_run(job_id)
    try:
        name = run_history.clean_run_name(body.name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        stored = run_history.write_run_name(settings.RESULTS_DIR, path.stem, name)
    except OSError:
        logger.exception("Could not store the name of run %s", path.stem)
        raise HTTPException(status_code=500, detail="The name could not be saved. Try again.")
    return RunNameResponse(job_id=path.stem, name=stored)


class RunConfigResponse(BaseModel):
    job_id: str
    data_file_id: Optional[str] = None
    data_file_name: Optional[str] = None
    # Whether the server still holds the run's data file.
    data_file_available: bool = False
    # The workflow configuration the run was submitted with; null for a run
    # saved before configurations were stored.
    config: Optional[Dict[str, Any]] = None
    # The dashboard builder's state at submission; null when the run was not
    # submitted from the builder or predates this.
    builder_state: Optional[Dict[str, Any]] = None


def _run_metadata(path: Path) -> Dict[str, Any]:
    try:
        results = _load_for_summary(path)
    except Exception:
        logger.warning("Could not read result file %s", path.name)
        raise HTTPException(status_code=404, detail="This run's results could not be read.")
    metadata = results.get("metadata") if isinstance(results, dict) else None
    return metadata if isinstance(metadata, dict) else {}


@router.get("/runs/{job_id}/config", response_model=RunConfigResponse)
def get_run_config(job_id: str) -> RunConfigResponse:
    """What a run was submitted with: its data file and, when stored, its settings."""
    path = _stored_run(job_id)
    metadata = _run_metadata(path)
    stored_file = metadata.get("data_file")
    stored_name = metadata.get("data_file_name")
    data = _data_file(
        {
            "data_file": stored_file if isinstance(stored_file, str) else None,
            "data_file_name": stored_name if isinstance(stored_name, str) else None,
        },
        _job_record(path.stem),
    )
    available = False
    if data["data_file_id"]:
        try:
            from api.routes.data import _find_data_file

            validate_safe_id(data["data_file_id"], "data_file_id")
            available = _find_data_file(data["data_file_id"]) is not None
        except (HTTPException, OSError):
            available = False

    config = run_history.submitted_config(metadata)
    builder_state = None
    if config is not None:
        config = dict(config)
        candidate = config.pop("builder_state", None)
        builder_state = candidate if isinstance(candidate, dict) and candidate else None
    return RunConfigResponse(
        job_id=path.stem,
        data_file_available=available,
        config=config,
        builder_state=builder_state,
        **data,
    )


class RunComparison(BaseModel):
    a: RunSummary
    b: RunSummary
    # One row per metric: each run's best score and which run is better.
    metrics: List[Dict[str, Any]]
    # What differs between the two runs' set-up, as field names.
    differences: List[str]


def _stats_of(path: Path) -> List[Any]:
    try:
        results = _load_for_summary(path)
    except Exception:
        logger.warning("Could not read result file %s", path.name)
        raise HTTPException(status_code=404, detail="This run's results could not be read.")
    stats = results.get("stats") if isinstance(results, dict) else None
    return stats if isinstance(stats, list) else []


@router.get("/compare", response_model=RunComparison)
def compare_runs(
    a: str = Query(..., max_length=100, description="Job id of the first run."),
    b: str = Query(..., max_length=100, description="Job id of the second run."),
) -> RunComparison:
    """Two stored runs side by side: their set-up and their best scores.

    A metric is ranked between the runs only when both scored it on the same
    kind of rows (both holdout or both cross-validation).
    """
    row_a, row_b = _row_or_404(a), _row_or_404(b)
    if row_a["job_id"] == row_b["job_id"]:
        raise HTTPException(status_code=400, detail="Choose two different runs to compare.")
    metrics = run_history.compare_metrics(
        row_a["primary_metric"],
        row_b["primary_metric"],
        _stats_of(_stored_run(row_a["job_id"])),
        _stats_of(_stored_run(row_b["job_id"])),
    )
    differences = [
        field
        for field in ("data_file_id", "outcome", "fit_mode", "tuning_method", "primary_metric")
        if row_a.get(field) != row_b.get(field)
    ]
    return RunComparison(
        a=RunSummary(**row_a), b=RunSummary(**row_b), metrics=metrics, differences=differences
    )
