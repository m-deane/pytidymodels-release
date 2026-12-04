"""
Run every workflow of a set through one nested cross-validation design.

:func:`nested_workflow_map` is the set-level counterpart of
:func:`py_tune.nested_tune`. Each workflow runs through the orchestrator it
would have run through by hand, on the same :class:`py_rsample.NestedResamples`
design and with the same master ``seed``, so every workflow gets the same outer
folds and the same per-fold ``tuning_seed``/``outer_fit_seed``. Each element of
the result is exactly that hand call's :class:`py_tune.NestedTuneResults`.
What the set adds is the pairing on folds and seeds, and readers that keep the
workflow id beside every row.

Routing: a workflow with no ``tune()`` placeholder is sent to
:func:`py_tune.nested_fit_resamples` whatever ``fn`` names (R
``route_workflow()``); ``tuner_args`` and ``select`` are not handed to it.

Checks: every workflow is judged before any model is fit (reserved
``tuner_args``, the racing ``burn_in`` rule, a tuned workflow under
``fn="nested_fit_resamples"``), and every refusal names the workflow.
Errors raised while a workflow runs, and the failed-fold / partial-summary
warnings of its run and readers, are re-raised with ``Workflow '<id>': `` in
front of the message (R ``for_workflow()``).

Seed envelope: the global NumPy RNG state is captured on entry, reinstated
before every workflow and put back on exit (R's ``.Random.seed`` envelope), so
a workflow never inherits draws made by the one before it. Reproducible pairing
of folds needs an explicit ``seed=``; with ``seed=None`` each tuner draws fresh
entropy, as a hand call would.

R reference: ``nestedtune::nested_workflow_map()`` (``R/nested-workflow-map.R``)
and the ``nested_results_set`` readers (``R/nested-results-set.R``).
:meth:`NestedResultsSet.rank_results` has no R counterpart: R deliberately
registers no ranking because picking a workflow by its nested estimates is a
selection the outer loop did not nest. The method is provided for comparison,
and its docstring repeats that caveat.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Literal, Mapping, Optional

import numpy as np
import pandas as pd

from py_rsample.nested import NestedResamples
from py_tune.last_fit import _unresolved_tune_labels
from py_tune.nested import (
    _RACE_TUNERS,
    _RESERVED_TUNER_ARGS,
    TUNERS,
    NestedTuneResults,
    _check_common,
    _check_race_burn_in,
    nested_fit_resamples,
    nested_tune,
)
from py_tune.selection import SelectionRule

from .ranking import _is_lower_better

FIT_RESAMPLES = "nested_fit_resamples"

#: Accepted ``fn`` values: ``nested_<tuner>`` for every py_tune tuner, plus
#: ``nested_fit_resamples``. Bare tuner names (``"grid"``) are also accepted.
MAP_ORCHESTRATORS = tuple(sorted(f"nested_tune_{t}" for t in TUNERS)) + (FIT_RESAMPLES,)

# Warnings an element's run or reader raises that are about one workflow.
_WORKFLOW_WARNING_MARKERS = ("outer folds failed", "outer folds; failed")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedResultsSet:
    """One :class:`py_tune.NestedTuneResults` per workflow of a set.

    Attributes:
        results: ``{wflow_id: NestedTuneResults}`` in set order.
        workflows: ``{wflow_id: workflow}`` (the workflows as given).
        routes: ``{wflow_id: orchestrator}``: ``fn`` or ``"nested_fit_resamples"``.
        fn: The orchestrator the map was called with (``nested_tune_*`` form).

    Readers stack each element's own table under a leading ``wflow_id``
    column. A reader that summarises completed folds leaves out a workflow
    with no completed fold (warning naming it) and raises ``ValueError`` when
    no workflow has one; ``collect_notes`` keeps every workflow.
    """

    results: Dict[str, NestedTuneResults]
    workflows: Dict[str, Any]
    routes: Dict[str, str]
    fn: str

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[str]:
        return iter(self.results)

    def __getitem__(self, wflow_id: str) -> NestedTuneResults:
        self._match_id(wflow_id)
        return self.results[wflow_id]

    @property
    def wflow_ids(self) -> List[str]:
        return list(self.results)

    def extract_workflow(self, wflow_id: str):
        """The workflow the set ran under ``wflow_id`` (with its ``tune()`` placeholders)."""
        self._match_id(wflow_id)
        return self.workflows[wflow_id]

    # -- readers ------------------------------------------------------------

    def collect_metrics(
        self,
        summarize: bool = True,
        weights: Optional[Mapping[str, float]] = None,
        type: Literal["long", "wide"] = "long",
    ) -> pd.DataFrame:
        """Outer metrics of every workflow, ``wflow_id`` first.

        Args:
            summarize: As :meth:`NestedTuneResults.collect_metrics`.
            weights: ``{outer_id: weight}``, applied to every workflow (they
                share the outer folds).
            type: ``"long"`` (one row per metric) or ``"wide"`` (one column per
                metric holding ``mean``, or ``value`` when ``summarize=False``).
        """
        if type not in ("long", "wide"):
            raise ValueError(f"type must be 'long' or 'wide', got {type!r}")
        out = self._stack(lambda r: r.collect_metrics(summarize=summarize, weights=weights))
        if type == "wide":
            out = _pivot_metrics_wide(out)
        return out

    def collect_selections(self) -> pd.DataFrame:
        """What each workflow's selection rule picked per outer fold, ``wflow_id`` first.

        Parameter columns are the union over workflows; an untuned workflow's
        rows hold NaN there.
        """
        return self._stack(lambda r: r.collect_selections())

    def collect_inner_metrics(self) -> pd.DataFrame:
        """Inner tuning metrics of every tuned workflow, ``wflow_id`` first."""
        return self._stack(lambda r: r.collect_inner_metrics())

    def collect_predictions(self) -> pd.DataFrame:
        """Outer assessment-set predictions of every workflow, ``wflow_id`` first."""
        return self._stack(lambda r: r.collect_predictions())

    def collect_notes(self) -> pd.DataFrame:
        """Notes of every fold of every workflow, failed ones included."""
        return self._stack(lambda r: r.collect_notes(), completed_only=False)

    def agreement(self) -> pd.DataFrame:
        """Each workflow's :meth:`NestedTuneResults.agreement`, ``wflow_id`` first.

        An untuned workflow selects nothing and contributes no rows.
        """
        return self._stack(lambda r: r.agreement())

    def rank_results(
        self,
        metric: Optional[str] = None,
        maximize: Optional[bool] = None,
        n: Optional[int] = None,
    ) -> pd.DataFrame:
        """Rank the workflows by their outer (nested) estimate of ``metric``.

        Args:
            metric: Outer metric to rank on. Defaults to the first metric of
                the first workflow with a completed fold.
            maximize: Direction. Defaults to the metric's registered direction
                (``rmse``/``mae``/... minimised, others maximised).
            n: Keep only the top ``n`` rows.

        Returns:
            ``rank``, ``wflow_id``, ``route``, ``metric``, ``mean``,
            ``std_err``, ``n``, best first (NaN means last; ties keep set order).

        Caveat:
            Each mean is an honest estimate of its own workflow's
            tune-then-select procedure, but choosing the top row is a further
            selection the outer loop did not nest, so the winner's mean is
            optimistic, more so with many workflows or few outer folds. Compare
            ``std_err`` before reading a small gap as a real difference. R
            ``nestedtune`` offers no ranking for this reason.
        """
        cm = self.collect_metrics()
        if metric is None:
            metric = str(cm["metric"].iloc[0])
        if metric not in set(cm["metric"]):
            raise ValueError(
                f"{metric!r} is not in the outer metrics of this run: "
                f"{list(pd.unique(cm['metric']))}"
            )
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            raise ValueError(f"n must be a positive int or None, got {n!r}")
        if maximize is None:
            maximize = not _is_lower_better(metric)
        sub = cm[cm["metric"] == metric].copy()
        sub["route"] = sub["wflow_id"].map(self.routes)
        sub = sub.sort_values(
            "mean", ascending=not maximize, kind="stable", na_position="last"
        ).reset_index(drop=True)
        sub.insert(0, "rank", np.arange(1, len(sub) + 1))
        sub = sub[["rank", "wflow_id", "route", "metric", "mean", "std_err", "n"]]
        return sub.head(n).reset_index(drop=True) if n is not None else sub

    # -- internals ----------------------------------------------------------

    def _match_id(self, wflow_id: str) -> None:
        if wflow_id not in self.results:
            raise KeyError(f"Unknown wflow_id {wflow_id!r}; the set holds {list(self.results)}")

    def _stack(
        self, reader: Callable[[NestedTuneResults], pd.DataFrame], completed_only: bool = True
    ) -> pd.DataFrame:
        ids = self.wflow_ids
        if completed_only:
            done = [w for w in ids if any(self.results[w].completed)]
            if not done:
                raise ValueError(
                    "No outer fold of any workflow completed, so there is nothing to "
                    f"collect: all {len(ids)} workflow(s) failed on every outer fold. "
                    "See collect_notes() for the stage each fold failed at."
                )
            for w in ids:
                if w not in done:
                    warnings.warn(
                        f"Workflow {w!r}: no outer fold completed, so this table leaves "
                        "it out. Its notes (collect_notes()) say what went wrong.",
                        UserWarning,
                        stacklevel=3,
                    )
            ids = done
        frames = []
        for w in ids:
            with _for_workflow(w):
                tbl = reader(self.results[w])
            if "wflow_id" in tbl.columns:
                raise ValueError(
                    f"Cannot stack workflow {w!r}: its table carries a column named "
                    "'wflow_id', the column the set names each workflow by. Give the "
                    "parameter another id."
                )
            tbl = tbl.copy()
            tbl.insert(0, "wflow_id", w)
            frames.append(tbl)
        non_empty = [f for f in frames if len(f)]
        if not non_empty:
            return frames[0].iloc[0:0].reset_index(drop=True)
        return pd.concat(non_empty, ignore_index=True)


def _pivot_metrics_wide(long: pd.DataFrame) -> pd.DataFrame:
    """One column per metric (R ``pivot_metrics_wide()``), keys in first-seen order."""
    value = "mean" if "mean" in long.columns else "value"
    dropped = {"metric", "value", "mean", "n", "std_err", "std", "weight"}
    keys = [c for c in long.columns if c not in dropped]
    metrics = list(pd.unique(long["metric"]))
    clash = [m for m in metrics if m in keys]
    if clash:
        raise ValueError(
            f"Cannot widen the metrics: metric(s) named like a key column: {clash}. "
            "Use type='long'."
        )
    if long.duplicated(keys + ["metric"]).any():
        raise ValueError(
            "Cannot widen the metrics: a metric has more than one value for the same "
            "row. Use type='long'."
        )
    rows: Dict[tuple, Dict[str, Any]] = {}
    for rec in long[keys + ["metric", value]].itertuples(index=False):
        key = tuple(rec[: len(keys)])
        rows.setdefault(key, dict(zip(keys, key)))[rec[len(keys)]] = rec[len(keys) + 1]
    return pd.DataFrame(list(rows.values()), columns=keys + metrics)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def nested_workflow_map(
    object: Any,
    resamples: NestedResamples,
    fn: str = "nested_tune_grid",
    *,
    tuner_args: Optional[dict] = None,
    metrics=None,
    select: Optional[SelectionRule] = None,
    seed: Optional[int] = None,
    n_jobs: Optional[int] = None,
    inner_n_jobs: Optional[int] = None,
    on_fold_error: Literal["record", "raise"] = "record",
    verbose: bool = False,
) -> NestedResultsSet:
    """Run every workflow of a set through one nested design.

    Args:
        object: A :class:`WorkflowSet`, or a ``{wflow_id: workflow}`` mapping.
        resamples: One :class:`py_rsample.NestedResamples` design shared by
            every workflow.
        fn: The orchestrator for tuned workflows: one of
            :data:`MAP_ORCHESTRATORS` (``"nested_tune_grid"`` default,
            ``"nested_tune_random"``, ..., ``"nested_fit_resamples"``) or a bare
            tuner name (``"grid"``). A workflow with no ``tune()`` placeholder
            is routed to ``nested_fit_resamples`` regardless.
        tuner_args: Tuner arguments, shared, or a dict keyed by ``wflow_id``
            (any key overlap with the ids makes it per-workflow; a workflow
            missing from it gets ``{}``). Not passed to untuned workflows.
        metrics, select, seed, n_jobs, inner_n_jobs, on_fold_error: Shared;
            as :func:`py_tune.nested_tune`. The shared ``seed`` gives every
            workflow the same per-fold seeds. ``select`` applies to tuned
            workflows only.
        verbose: Print a line as each workflow starts and finishes.

    Returns:
        :class:`NestedResultsSet`.

    Raises:
        TypeError / ValueError: before any model is fit, for an unknown
            ``fn``, an empty set, a design that is not ``NestedResamples``, or a
            workflow its route refuses (message names the workflow).
    """
    workflows = _as_workflow_dict(object)
    fn = _normalize_fn(fn)
    _check_common(resamples, select, on_fold_error, seed)
    if not isinstance(verbose, bool):
        raise TypeError(f"verbose must be True or False, got {verbose!r}")

    ids = list(workflows)
    if isinstance(tuner_args, dict) and set(tuner_args) & set(ids):
        per_wf = {w: tuner_args.get(w, {}) for w in ids}
    else:
        per_wf = {w: tuner_args for w in ids}

    # Every workflow judged before any runs, each refusal naming it.
    routes: Dict[str, str] = {}
    for w in ids:
        with _for_workflow(w):
            routes[w] = _route(workflows[w], fn)
            if routes[w] != FIT_RESAMPLES:
                per_wf[w] = _check_tuned_args(per_wf[w], fn[len("nested_tune_") :], resamples)

    entry_state = np.random.get_state()
    results: Dict[str, NestedTuneResults] = {}
    try:
        for i, w in enumerate(ids, start=1):
            np.random.set_state(entry_state)
            event = "resampling" if routes[w] == FIT_RESAMPLES else "tuning"
            label = f"{i} of {len(ids)} {event}: {w}"
            if verbose:
                print(f"i {label}", flush=True)
            started = time.perf_counter()
            with _for_workflow(w):
                if routes[w] == FIT_RESAMPLES:
                    results[w] = nested_fit_resamples(
                        workflows[w],
                        resamples,
                        metrics=metrics,
                        seed=seed,
                        n_jobs=n_jobs,
                        on_fold_error=on_fold_error,
                    )
                else:
                    results[w] = nested_tune(
                        workflows[w],
                        resamples,
                        tuner=fn[len("nested_tune_") :],
                        tuner_args=per_wf[w],
                        metrics=metrics,
                        select=select,
                        seed=seed,
                        n_jobs=n_jobs,
                        inner_n_jobs=inner_n_jobs,
                        on_fold_error=on_fold_error,
                    )
            if verbose:
                print(f"v {label} ({time.perf_counter() - started:.1f}s)", flush=True)
    finally:
        np.random.set_state(entry_state)

    return NestedResultsSet(results=results, workflows=dict(workflows), routes=routes, fn=fn)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _as_workflow_dict(object: Any) -> Dict[str, Any]:
    wfs = getattr(object, "workflows", object)
    if not isinstance(wfs, Mapping):
        raise TypeError(
            "object must be a WorkflowSet or a {wflow_id: workflow} mapping, "
            f"got {type(object).__name__}"
        )
    if len(wfs) == 0:
        raise ValueError("nested_workflow_map() needs at least one workflow.")
    bad = [k for k in wfs if not isinstance(k, str)]
    if bad:
        raise TypeError(f"wflow_id values must be strings, got {bad!r}")
    return dict(wfs)


def _normalize_fn(fn: Any) -> str:
    if isinstance(fn, str):
        if fn in MAP_ORCHESTRATORS:
            return fn
        if fn in TUNERS:
            return f"nested_tune_{fn}"
        if fn == "fit_resamples":
            return FIT_RESAMPLES
    raise ValueError(f"fn must be one of {list(MAP_ORCHESTRATORS)}, got {fn!r}")


def _route(workflow, fn: str) -> str:
    tuned = bool(_unresolved_tune_labels(workflow))
    if not tuned:
        return FIT_RESAMPLES
    if fn == FIT_RESAMPLES:
        raise ValueError(
            "nested_fit_resamples() needs a workflow without tune() placeholders "
            f"(found {', '.join(_unresolved_tune_labels(workflow))}). "
            "Map with a nested_tune_* fn to tune them."
        )
    return fn


def _check_tuned_args(args: Any, tuner: str, resamples: NestedResamples) -> dict:
    if args is None:
        args = {}
    if not isinstance(args, Mapping):
        raise TypeError(f"tuner_args must be a dict, got {type(args).__name__}")
    args = dict(args)
    reserved = sorted(_RESERVED_TUNER_ARGS & set(args))
    if reserved:
        raise ValueError(
            f"tuner_args may not contain {reserved}: nested_tune sets metrics=, seed= "
            "(per-fold, from the master seed) and n_jobs= (inner_n_jobs=) itself."
        )
    if tuner in _RACE_TUNERS:
        _check_race_burn_in(resamples, args.get("control"))
    return args


def _prefixed(exc: BaseException, wflow_id: str) -> BaseException:
    msg = f"Workflow {wflow_id!r}: {exc}"
    try:
        new = type(exc)(msg)
    except Exception:
        new = RuntimeError(msg)
    return new


@contextlib.contextmanager
def _for_workflow(wflow_id: str):
    """Re-raise errors, and re-emit per-workflow warnings, naming the workflow."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        except Exception as exc:  # noqa: BLE001 - re-raised with the id
            err = exc
        else:
            err = None
    for w in caught:
        text = str(w.message)
        if issubclass(w.category, UserWarning) and any(
            m in text for m in _WORKFLOW_WARNING_MARKERS
        ):
            warnings.warn(f"Workflow {wflow_id!r}: {text}", w.category, stacklevel=4)
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if err is not None:
        raise _prefixed(err, wflow_id) from err
