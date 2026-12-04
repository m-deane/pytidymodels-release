"""
Multi-round WorkflowSet search driven by :class:`~py_workflows.IterationState`.

Closes the ultrareview FEAT-ITER gap: CRUD alone only stores shortlists;
:func:`iterative_search` actually builds candidates, fits resamples, updates
state, and stops on convergence / max rounds / empty candidate pool.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from py_workflows import IterationState
from py_workflows.iteration_state import search_fingerprint
from py_workflowsets.workflowset import WorkflowSet, WorkflowSetResults

CandidateFn = Callable[[IterationState, int], Union[WorkflowSet, List[Any], None]]


@dataclass
class IterativeSearchResults:
    """Outcome of :func:`iterative_search`."""

    state: IterationState
    last_results: Optional[WorkflowSetResults]
    round_metrics: List[pd.DataFrame] = field(default_factory=list)
    convergence_reason: str = "max_rounds"
    formulas_by_round: List[List[str]] = field(default_factory=list)

    @property
    def shortlist_ids(self) -> List[str]:
        return list(self.state.shortlist_ids or [])

    @property
    def best_wflow_id(self) -> Optional[str]:
        return self.state.best_wflow_id

    @property
    def best_formula(self) -> Optional[str]:
        """Formula of the running best across all rounds (None if unknown)."""
        return self.state.best_formula

    @property
    def best_round(self) -> Optional[int]:
        """Round (1-based) in which the running best was found."""
        return self.state.best_round

    @property
    def best_score(self) -> Optional[float]:
        """Primary-metric value of the running best (== best across rounds)."""
        return self.state.best_metric()

    @property
    def best_se(self) -> Optional[float]:
        """Resample standard error of the running best (None without std/n)."""
        return self.state.best_se

    @property
    def n_near_ties(self) -> Optional[int]:
        """Other evaluated candidates within one ``best_se`` of the best."""
        return self.state.n_near_ties

    @property
    def score_table(self) -> pd.DataFrame:
        """Every evaluated candidate: wflow_id, formula, round, mean, std_err, n."""
        cols = ["wflow_id", "formula", "round", "mean", "std_err", "n"]
        return pd.DataFrame(self.state.score_table, columns=cols)

    @property
    def converged(self) -> bool:
        return self.convergence_reason == "converged"

    @property
    def no_improvement(self) -> bool:
        return self.convergence_reason == "no_improvement"


def _parse_rhs_terms(formula: str) -> List[str]:
    if "~" not in formula:
        return []
    rhs = formula.split("~", 1)[1].strip()
    if rhs in {".", "1"}:
        return [rhs]
    return [t.strip() for t in re.split(r"\s*\+\s*", rhs) if t.strip()]


def _expand_from_best(best_formula: str, predictor_pool: Sequence[str], outcome: str) -> List[str]:
    """Add/drop one term from the best formula using unused predictors."""
    terms = _parse_rhs_terms(best_formula)
    if terms == ["."]:
        return []
    term_set = set(terms)
    out: List[str] = []
    for p in predictor_pool:
        if p not in term_set and p != outcome:
            out.append(f"{outcome} ~ {' + '.join(terms + [p])}" if terms else f"{outcome} ~ {p}")
    if len(terms) > 1:
        for i, _t in enumerate(terms):
            kept = [t for j, t in enumerate(terms) if j != i]
            if kept:
                out.append(f"{outcome} ~ {' + '.join(kept)}")
    return out


def _outcome_from_formulas(formulas: Sequence[str]) -> str:
    for f in formulas:
        if "~" in f:
            return f.split("~", 1)[0].strip()
    return "y"


def _predictor_pool(data: pd.DataFrame, outcome: str, formulas: Sequence[str]) -> List[str]:
    cols = [
        c
        for c in data.columns
        if c != outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
    ]
    # Prefer predictors mentioned in formulas, then remaining columns
    mentioned: List[str] = []
    for f in formulas:
        for t in _parse_rhs_terms(f):
            base = t
            if base not in mentioned and base in cols:
                mentioned.append(base)
    rest = [c for c in cols if c not in mentioned]
    return mentioned + rest


def _workflow_formulas(wf_set: WorkflowSet) -> Dict[str, str]:
    """Map wflow_id -> formula string, read from each workflow's preprocessor."""
    formula_map: Dict[str, str] = {}
    workflows = getattr(wf_set, "workflows", None) or {}
    for wid, wf in workflows.items():
        pre = getattr(wf, "preprocessor", None)
        if isinstance(pre, str) and "~" in pre:
            formula_map[str(wid)] = pre
    return formula_map


def _prefix_ids_with_round(wf_set: WorkflowSet, round_idx: int) -> WorkflowSet:
    """Return a WorkflowSet whose ids are prefixed ``r<round>_`` (ids restart per round)."""
    prefix = f"r{round_idx}_"
    workflows = {f"{prefix}{wid}": wf for wid, wf in wf_set.workflows.items()}
    info = getattr(wf_set, "info", None)
    if info is not None and "wflow_id" in getattr(info, "columns", []):
        info = info.copy()
        info["wflow_id"] = prefix + info["wflow_id"].astype(str)
    return WorkflowSet(workflows=workflows, info=info)


def _enrich_metrics_with_formula(metrics: pd.DataFrame, wf_set: WorkflowSet) -> pd.DataFrame:
    """Attach a ``formula`` column for IterationState.formulas_tried tracking."""
    out = metrics.copy()
    if "formula" in out.columns:
        return out
    if "wflow_id" not in out.columns:
        return out

    formula_map = _workflow_formulas(wf_set)

    if not formula_map:
        return out

    out["formula"] = out["wflow_id"].astype(str).map(formula_map)
    return out


def _build_workflowset(formulas: Sequence[str], models: Sequence[Any]) -> WorkflowSet:
    if not formulas:
        raise ValueError("Cannot build WorkflowSet with an empty formula list")
    if not models:
        raise ValueError("Cannot build WorkflowSet with an empty model list")
    return WorkflowSet.from_cross(formulas=list(formulas), models=list(models))


def _select_formulas_for_round(
    *,
    round_idx: int,
    state: IterationState,
    formula_pool: Sequence[str],
    models: Sequence[Any],
    data: pd.DataFrame,
    candidate_policy: str,
    candidate_fn: Optional[CandidateFn],
    max_new_formulas: int,
) -> Tuple[Optional[WorkflowSet], List[str]]:
    """Return (WorkflowSet or None, formulas used this round)."""
    if candidate_fn is not None:
        built = candidate_fn(state, round_idx)
        if built is None:
            return None, []
        if not isinstance(built, WorkflowSet):
            # list of workflows — wrap
            wf_set = WorkflowSet()
            for i, wf in enumerate(built):
                wf_set = wf_set.add_workflow(wf, id=f"custom_{i}")
            built = wf_set
        # Real formulas come from each workflow's preprocessor (info["preprocessor"]
        # only holds the *kind*, e.g. the literal string "formula").
        formulas = list(dict.fromkeys(_workflow_formulas(built).values()))
        return built, formulas

    unused = state.filter_new_formulas(list(formula_pool))
    outcome = _outcome_from_formulas(formula_pool)
    pool = _predictor_pool(data, outcome, formula_pool)

    if round_idx == 1:
        # First round: take unused pool formulas (or all if fresh state)
        chosen = unused[:max_new_formulas] if unused else list(formula_pool)[:max_new_formulas]
    elif candidate_policy == "pool_only":
        chosen = unused[:max_new_formulas]
    elif candidate_policy == "shortlist_expand":
        chosen = list(unused[: max(1, max_new_formulas // 2)])
        # Expand around the running best, not whatever was tried last.
        best_f = state.best_formula
        if best_f is None and state.formulas_tried:
            best_f = state.formulas_tried[-1]  # legacy state without best_formula
        if best_f:
            expansions = state.filter_new_formulas(_expand_from_best(best_f, pool, outcome))
            for f in expansions:
                if f not in chosen:
                    chosen.append(f)
                if len(chosen) >= max_new_formulas:
                    break
        # Always re-evaluate shortlist formulas with same models if nothing new
        if not chosen and best_f:
            chosen = [best_f]
    else:
        raise ValueError(
            f"Unknown candidate_policy={candidate_policy!r}. "
            "Use 'shortlist_expand', 'pool_only', or pass candidate_fn=."
        )

    chosen = [f for f in chosen if f]
    if not chosen:
        return None, []
    return _build_workflowset(chosen, models), chosen


def iterative_search(
    data: pd.DataFrame,
    formulas: Sequence[str],
    models: Sequence[Any],
    resamples: Any,
    *,
    metrics: Any = None,
    primary_metric: str = "rmse",
    minimize: bool = True,
    max_rounds: int = 5,
    top_n: int = 5,
    convergence_threshold: float = 1e-4,
    patience: int = 2,
    state_path: Optional[str] = None,
    on_fingerprint_mismatch: str = "warn",
    candidate_policy: str = "shortlist_expand",
    candidate_fn: Optional[CandidateFn] = None,
    max_new_formulas: int = 8,
    n_jobs: Optional[int] = 1,
    verbose: bool = False,
    on_progress: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> IterativeSearchResults:
    """
    Run a multi-round WorkflowSet search with :class:`~py_workflows.IterationState`.

    Parameters
    ----------
    data : DataFrame
        Training frame (full resamples object will split internally).
    formulas : sequence of str
        Initial / pool of formulas. Round 1 uses these; later rounds draw
        unused pool members and/or one-term expansions (``shortlist_expand``).
    models : sequence of ModelSpec
        Models crossed with each round's formulas.
    resamples : rsample object
        e.g. ``vfold_cv(data, v=5)``.
    metrics : metric_set, optional
        Defaults to rmse / mae / r_squared.
    primary_metric, minimize, top_n, convergence_threshold
        Forwarded to :meth:`IterationState.update`.
    patience : int, default 2
        Stop with ``convergence_reason="no_improvement"`` after this many
        consecutive rounds that fail to improve on the running best. A
        negligible *improvement* (below ``convergence_threshold``) stops with
        ``"converged"``. A single worse round never stops the search.
    max_rounds : int
        Hard stop.
    state_path : str, optional
        JSON path for resume via :meth:`IterationState.load` / ``save``.
        The state file records a data / resample fingerprint
        (:func:`py_workflows.iteration_state.search_fingerprint`).
    on_fingerprint_mismatch : {'warn', 'raise', 'ignore'}, default 'warn'
        What to do when a resumed state was produced on different data or
        folds (row count, data hash, fold count or fold indices differ), which
        makes the stored running best incomparable with new rounds. Legacy
        state files without a fingerprint adopt the current one silently.
    candidate_policy : {'shortlist_expand', 'pool_only'}
        Built-in policies when ``candidate_fn`` is None.
    candidate_fn : callable, optional
        ``(state, round_idx) -> WorkflowSet | list[Workflow] | None``.
    max_new_formulas : int
        Cap on formulas evaluated per round.
    n_jobs, verbose
        Passed to ``WorkflowSet.fit_resamples``.
    on_progress : callable, optional
        ``(progress_0_to_1, message)``.
    cancel_check : callable, optional
        Return True to abort between rounds.

    Returns
    -------
    IterativeSearchResults
        ``best_formula`` / ``best_round`` / ``best_score`` / ``best_wflow_id``
        describe the running best across *all* rounds. Workflow ids are
        prefixed ``r<round>_`` (e.g. ``r2_formula_3_linear_reg``) so they are
        unique across rounds.
    """
    if metrics is None:
        from py_yardstick import mae, metric_set, r_squared, rmse

        metrics = metric_set(rmse, mae, r_squared)

    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    if not formulas:
        raise ValueError("formulas must be a non-empty sequence")
    if not models:
        raise ValueError("models must be a non-empty sequence")
    if on_fingerprint_mismatch not in {"warn", "raise", "ignore"}:
        raise ValueError(
            "on_fingerprint_mismatch must be 'warn', 'raise' or 'ignore', "
            f"got {on_fingerprint_mismatch!r}"
        )

    state = (
        IterationState.load(state_path)
        if state_path
        else IterationState(convergence_threshold=convergence_threshold)
    )
    state.convergence_threshold = convergence_threshold
    state.patience = patience
    fingerprint = search_fingerprint(data, resamples)
    if state.current_round > 0:
        # Resumed state: rounds are only comparable on the same rows and folds.
        state.check_fingerprint(fingerprint, on_mismatch=on_fingerprint_mismatch)
    else:
        state.fingerprint = fingerprint

    round_metrics: List[pd.DataFrame] = []
    formulas_by_round: List[List[str]] = []
    last_results: Optional[WorkflowSetResults] = None
    successful_rounds = 0
    reason = "max_rounds"

    for loop_i in range(1, max_rounds + 1):
        if cancel_check is not None and cancel_check():
            reason = "cancelled"
            break

        # Next logical round for candidate policy (supports resume).
        policy_round = state.current_round + 1

        if on_progress:
            on_progress(
                (loop_i - 1) / max_rounds,
                f"Round {policy_round}: building candidates",
            )

        wf_set, used_formulas = _select_formulas_for_round(
            round_idx=policy_round,
            state=state,
            formula_pool=formulas,
            models=models,
            data=data,
            candidate_policy=candidate_policy,
            candidate_fn=candidate_fn,
            max_new_formulas=max_new_formulas,
        )

        if wf_set is None or (hasattr(wf_set, "workflows") and len(wf_set.workflows) == 0):
            reason = "no_candidates"
            if verbose:
                print(f"Round {policy_round}: no new candidates — stopping")
            break

        wf_set = _prefix_ids_with_round(wf_set, policy_round)
        for f in used_formulas:
            state.mark_formula_tried(f)
        formulas_by_round.append(list(used_formulas))

        if on_progress:
            on_progress(
                (loop_i - 0.5) / max_rounds,
                f"Round {policy_round}: fitting resamples",
            )

        try:
            results = wf_set.fit_resamples(
                resamples, metrics=metrics, n_jobs=n_jobs, verbose=verbose
            )
            metrics_df = results.collect_metrics(summarize=True)
        except Exception as exc:
            warnings.warn(
                f"iterative_search round {policy_round}: fit_resamples failed: {exc}",
                UserWarning,
                stacklevel=2,
            )
            continue

        if metrics_df is None or metrics_df.empty:
            warnings.warn(
                f"iterative_search round {policy_round}: empty metrics — skipping state update",
                UserWarning,
                stacklevel=2,
            )
            continue

        metrics_df = _enrich_metrics_with_formula(metrics_df, wf_set)
        last_results = results
        round_metrics.append(metrics_df)
        successful_rounds += 1

        converged = state.update(
            metrics_df,
            primary_metric=primary_metric,
            minimize=minimize,
            top_n=top_n,
        )
        if state_path:
            state.save(state_path)

        if on_progress:
            on_progress(
                loop_i / max_rounds,
                f"Round {policy_round}: best={state.best_wflow_id}",
            )

        if converged:
            reason = state.stop_reason or "converged"
            break

    if successful_rounds == 0:
        # Cooperative cancel before any successful round is not empty-success —
        # return a cancelled result so callers/UI can distinguish intentional abort.
        if reason == "cancelled":
            if state_path:
                state.save(state_path)
            return IterativeSearchResults(
                state=state,
                last_results=None,
                round_metrics=round_metrics,
                convergence_reason="cancelled",
                formulas_by_round=formulas_by_round,
            )
        raise RuntimeError(
            "iterative_search(): every round failed or produced empty metrics "
            "(empty-success is not allowed). Check formulas, models, and resamples."
        )

    if state_path:
        state.save(state_path)

    return IterativeSearchResults(
        state=state,
        last_results=last_results,
        round_metrics=round_metrics,
        convergence_reason=reason,
        formulas_by_round=formulas_by_round,
    )


__all__ = ["IterativeSearchResults", "iterative_search"]
