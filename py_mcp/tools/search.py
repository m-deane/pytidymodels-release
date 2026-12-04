"""
Formula-search tools (F-31): ``py_workflowsets.iterative_search`` over MCP.

``run_formula_search`` runs the multi-round formula x model search in the same
killable worker process as the tuning tools (``run_with_timeout``, bounded by
``COMPUTATION_TIMEOUT_SECONDS``). Each round streams an MCP progress
notification, and the search state is saved after every round to a JSON file
named after the ``search_id`` (inside ``MCP_SEARCH_STATE_DIR``) so the search
can be resumed.

Two ways to stop a search:

* ``cancel_formula_search(search_id)`` -- cooperative: the loop stops at the
  next round boundary and ``run_formula_search`` *returns* its partial state
  (``status: cancelled``).
* Cancelling the MCP request itself -- the worker process is terminated at
  once; the response is discarded, but the rounds completed so far remain in
  the state file and ``resume=True`` continues from them.
"""

from __future__ import annotations

import json
import logging
import math
import multiprocessing
import os
import re
import threading

import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

# Module import (not ``from ... import``): in a spawn worker, unpickling
# ``_run_search`` imports py_mcp.server, which imports every tool module, so
# tuning may still be initialising here. Attributes are read at call time.
from py_mcp.tools import tuning as _tuning
from py_mcp.tools.model_params import build_model_spec

logger = logging.getLogger("py_mcp.tools.search")

# Bounds on one search call (F-6 style: validated before any worker starts).
SEARCH_LIMITS = {
    "max_rounds": (1, 20),
    "max_new_formulas": (1, 50),
    "top_n": (1, 50),
    "patience": (1, 20),
    "cv_folds": (2, 20),
}
MAX_INITIAL_FORMULAS = 100
MAX_SEARCH_MODELS = 5
_SEARCH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# search_id -> cancel Event for searches currently running in this server.
_ACTIVE: dict[str, object] = {}
_ACTIVE_LOCK = threading.Lock()


def _state_path(search_id: str) -> str:
    from py_mcp import config

    root = os.path.realpath(config.settings.search_state_dir)
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{search_id}.json")


def _check_limits(values: dict) -> None:
    for name, value in values.items():
        lo, hi = SEARCH_LIMITS[name]
        if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
            raise MCPToolError(
                f"{name}={value!r} is out of range",
                f"{name} must be an integer between {lo} and {hi}",
                "Lower the search size; the server also stops any search that exceeds "
                "COMPUTATION_TIMEOUT_SECONDS",
            )


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _run_search(
    df: pd.DataFrame,
    formulas: list[str],
    model_specs: list[dict],
    cv_folds: int,
    date_column: str | None,
    test_prop: float,
    primary_metric: str,
    max_rounds: int,
    top_n: int,
    patience: int,
    convergence_threshold: float,
    candidate_policy: str,
    max_new_formulas: int,
    state_path: str,
    cancel_event,
) -> dict:
    """Run ``iterative_search`` and return a picklable summary (worker side)."""
    from py_mcp.timeouts import report_progress
    from py_workflowsets.iterative_search import iterative_search
    from py_yardstick.metrics import metric_set

    train_df, _test_df = _tuning._split_train_test(df, test_prop, date_column)
    cv = _tuning._build_cv(train_df, cv_folds, date_column)
    models = [
        build_model_spec(
            _tuning._import_model_func(s["model_type"]),
            s.get("engine", "sklearn"),
            s.get("params", {}),
            default_unknown=False,
        )
        for s in model_specs
    ]
    metric_names = list(dict.fromkeys([primary_metric, "rmse", "mae", "r_squared"]))
    metrics = metric_set(*[_tuning._import_metric_func(m) for m in metric_names])

    resumed_from = 0
    if os.path.exists(state_path):
        from py_workflows.iteration_state import IterationState

        resumed_from = IterationState.load(state_path).current_round

    res = iterative_search(
        train_df,
        formulas,
        models,
        cv,
        metrics=metrics,
        primary_metric=primary_metric,
        minimize=_tuning._is_minimize(primary_metric),
        max_rounds=max_rounds,
        top_n=top_n,
        convergence_threshold=convergence_threshold,
        patience=patience,
        state_path=state_path,
        candidate_policy=candidate_policy,
        max_new_formulas=max_new_formulas,
        n_jobs=1,
        on_progress=lambda frac, msg: report_progress(frac, 1.0, msg),
        cancel_check=cancel_event.is_set,
    )
    table = res.score_table.sort_values("mean", ascending=_tuning._is_minimize(primary_metric))
    return {
        "convergence_reason": res.convergence_reason,
        "rounds_completed": len(res.formulas_by_round),
        "total_rounds": res.state.current_round,
        "resumed_from_round": resumed_from,
        "best_formula": res.best_formula,
        "best_wflow_id": res.best_wflow_id,
        "best_round": res.best_round,
        "best_score": _finite(res.best_score),
        "best_se": _finite(res.best_se),
        "n_near_ties": res.n_near_ties,
        "formulas_by_round": res.formulas_by_round,
        "top": table.head(top_n).to_dict(orient="records"),
        "n_train": len(train_df),
    }


@mcp.tool()
@handle_tool_error
def run_formula_search(
    ctx: Context,
    dataset_id: str,
    formulas: list[str],
    model_specs: list[dict] | None = None,
    search_id: str | None = None,
    resume: bool = False,
    max_rounds: int = 5,
    max_new_formulas: int = 8,
    top_n: int = 5,
    patience: int = 2,
    convergence_threshold: float = 1e-4,
    candidate_policy: str = "shortlist_expand",
    primary_metric: str = "rmse",
    cv_folds: int = 5,
    date_column: str | None = None,
    test_prop: float = 0.2,
) -> str:
    """Search for the best formula over several rounds of cross-validated fits.

    Long-running: sends a progress notification per round, honours MCP request
    cancellation, and can be stopped early with cancel_formula_search (it then
    returns the partial result). Use when you want the server to explore
    predictor subsets for you; to drive the comparison yourself, use
    from_cross_workflowset + fit_workflowset instead.

    Round 1 fits every formula in ``formulas`` against every model. Later
    rounds ("shortlist_expand") add one predictor at a time to the best
    formulas so far, or ("pool_only") use only unused formulas from the list.
    The search stops at max_rounds, when no candidates remain, when the
    improvement is below convergence_threshold, or after ``patience`` rounds
    without improvement. CV runs on the training split; the last
    ``test_prop`` share of rows is held out and not used.

    Parameters
    ----------
    dataset_id : str
        ID of a loaded dataset.
    formulas : list[str]
        Starting formulas, e.g. ["y ~ x1", "y ~ x2"]. All must share one outcome.
    model_specs : list[dict], optional
        Models to cross with each formula, like compare_workflows
        ({"model_type", "engine", "params"}). ``params`` may include ``mode``
        and ``quantile_levels``; those keys are applied with ``set_mode`` and
        are not factory arguments. Default: [{"model_type": "linear_reg"}].
    search_id : str, optional
        Name for this search (letters, digits, _ and -). Needed to cancel or
        resume it. Generated when omitted.
    resume : bool
        Continue a previous search with the same search_id from its saved
        state (it must use the same data and folds). False starts afresh.
    max_rounds, max_new_formulas, top_n, patience, convergence_threshold, candidate_policy
        Search controls (see py_workflowsets.iterative_search).
    primary_metric : str
        Metric that ranks candidates (default "rmse").
    cv_folds, date_column, test_prop
        Resampling, as in compare_workflows. Give date_column for time series.

    Returns
    -------
    str
        Markdown with the best formula and score table, plus a JSON summary
        block (status, convergence_reason, rounds_completed, best_formula, ...).
    """
    import uuid

    _check_limits(
        {
            "max_rounds": max_rounds,
            "max_new_formulas": max_new_formulas,
            "top_n": top_n,
            "patience": patience,
            "cv_folds": cv_folds,
        }
    )
    if not formulas or len(formulas) > MAX_INITIAL_FORMULAS:
        raise MCPToolError(
            f"formulas must contain 1 to {MAX_INITIAL_FORMULAS} formulas",
            f"Got {len(formulas or [])}",
            'Example: formulas=["y ~ x1", "y ~ x2"]',
        )
    outcomes = {f.split("~", 1)[0].strip() for f in formulas if "~" in f}
    if len(outcomes) != 1 or any("~" not in f for f in formulas):
        raise MCPToolError(
            "formulas must all be 'outcome ~ predictors' with the same outcome",
            f"Outcomes found: {sorted(outcomes)}",
            "Use one outcome column across all starting formulas",
        )
    if candidate_policy not in ("shortlist_expand", "pool_only"):
        raise MCPToolError(
            f"Unknown candidate_policy '{candidate_policy}'",
            "Valid: 'shortlist_expand', 'pool_only'",
            "Use 'shortlist_expand' to grow the best formulas one predictor at a time",
        )
    if not (isinstance(convergence_threshold, (int, float)) and convergence_threshold >= 0):
        raise MCPToolError(
            "convergence_threshold must be a non-negative number",
            f"Got {convergence_threshold!r}",
            "Use 1e-4 (default) or 0 to never stop on a small improvement",
        )
    model_specs = model_specs or [{"model_type": "linear_reg"}]
    if len(model_specs) > MAX_SEARCH_MODELS:
        raise MCPToolError(
            f"model_specs has {len(model_specs)} entries (limit {MAX_SEARCH_MODELS})",
            "Every model is fitted for every candidate formula in every round",
            "Search with one or two models, then compare the winners",
        )
    for spec in model_specs:
        if not isinstance(spec, dict) or not spec.get("model_type"):
            raise MCPToolError(
                "Each model_spec must have a 'model_type' key",
                f"Got spec: {spec}",
                'Example: {"model_type": "linear_reg"}',
            )
        _tuning._import_model_func(spec["model_type"])
    _tuning._import_metric_func(primary_metric)

    if search_id is None:
        search_id = f"search_{uuid.uuid4().hex[:8]}"
    if not _SEARCH_ID_RE.match(search_id):
        raise MCPToolError(
            f"Invalid search_id {search_id!r}",
            "search_id may contain only letters, digits, '_' and '-' (max 64)",
            "Pick a short name such as 'margin_search_1'",
        )

    df = ctx.lifespan_context.datasets.get(dataset_id)
    for col in [*outcomes, *([date_column] if date_column else [])]:
        if col not in df.columns:
            raise MCPToolError(
                f"Column '{col}' not found in dataset {dataset_id}",
                f"Available columns: {list(df.columns)}",
                "Check the formula outcome and date_column",
            )

    state_path = _state_path(search_id)
    if not resume and os.path.exists(state_path):
        os.remove(state_path)
    if resume and not os.path.exists(state_path):
        raise MCPToolError(
            f"No saved state for search_id '{search_id}'",
            "resume=True needs a previous run_formula_search with this search_id",
            "Run without resume=True to start a new search",
        )

    cancel_event = multiprocessing.get_context("spawn").Event()
    with _ACTIVE_LOCK:
        if search_id in _ACTIVE:
            raise MCPToolError(
                f"Search '{search_id}' is already running",
                "One run per search_id at a time",
                "Wait for it, cancel it with cancel_formula_search, or use another search_id",
            )
        _ACTIVE[search_id] = cancel_event

    from py_mcp.progress import mcp_progress
    from py_mcp.timeouts import run_with_timeout

    on_progress, heartbeat = mcp_progress(ctx, "run_formula_search", elapsed_progress=False)
    on_progress(0.0, 1.0, f"run_formula_search '{search_id}': starting")
    try:
        summary = run_with_timeout(
            _run_search,
            dict(
                df=df,
                formulas=list(formulas),
                model_specs=model_specs,
                cv_folds=cv_folds,
                date_column=date_column,
                test_prop=test_prop,
                primary_metric=primary_metric,
                max_rounds=max_rounds,
                top_n=top_n,
                patience=patience,
                convergence_threshold=float(convergence_threshold),
                candidate_policy=candidate_policy,
                max_new_formulas=max_new_formulas,
                state_path=state_path,
                cancel_event=cancel_event,
            ),
            tool_name="run_formula_search",
            on_progress=on_progress,
            heartbeat=heartbeat,
        )
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.pop(search_id, None)

    summary["search_id"] = search_id
    summary["status"] = "cancelled" if summary["convergence_reason"] == "cancelled" else "completed"
    summary["primary_metric"] = primary_metric
    return _format(summary)


def _format(summary: dict) -> str:
    top = pd.DataFrame(summary.get("top") or [])
    parts = [
        f"### Formula Search `{summary['search_id']}` ({summary['status']})",
        "",
        f"**Best formula**: `{summary['best_formula']}`",
        f"**Best {summary['primary_metric']} (CV mean)**: "
        + (f"{summary['best_score']:.4g}" if summary.get("best_score") is not None else "n/a")
        + (f" (SE {summary['best_se']:.4g})" if summary.get("best_se") is not None else ""),
        *(
            [
                f"**Candidates within one SE of the best**: {summary['n_near_ties']} "
                "(the ranking among them is not reliable)"
            ]
            if summary.get("n_near_ties")
            else []
        ),
        f"**Stopped because**: {summary['convergence_reason']} after "
        f"{summary['rounds_completed']} round(s) this call "
        f"({summary['total_rounds']} in total)",
        f"**Train rows used for CV**: {summary['n_train']}",
        "",
    ]
    if not top.empty:
        from py_mcp.serialization import dataframe_to_markdown

        parts += ["#### Top candidates", dataframe_to_markdown(top), ""]
    if summary["status"] == "cancelled":
        parts.append(
            f"Partial result: resume with run_formula_search(search_id='{summary['search_id']}', "
            "resume=True)."
        )
        parts.append("")
    parts += ["```json", json.dumps(summary, default=str, indent=2), "```"]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def cancel_formula_search(ctx: Context, search_id: str) -> str:
    """Ask a running run_formula_search to stop after its current round.

    The running call then returns its partial result (status "cancelled"),
    and the saved state can be resumed later with resume=True.

    Parameters
    ----------
    search_id : str
        The search_id given to (or reported by) run_formula_search.
    """
    with _ACTIVE_LOCK:
        event = _ACTIVE.get(search_id)
        running = sorted(_ACTIVE)
    if event is None:
        raise MCPToolError(
            f"No running formula search with search_id '{search_id}'",
            f"Running searches: {running or 'none'}",
            "The search may already have finished; check the run_formula_search result",
        )
    event.set()
    return (
        f"Cancellation requested for search `{search_id}`. It stops at the next round "
        "boundary and run_formula_search returns its partial result."
    )
