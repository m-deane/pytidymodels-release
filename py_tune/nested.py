"""
Nested tuning: tune on each inner rset, score the selection on its outer split.

For every outer fold ``k`` of a :class:`py_rsample.NestedResamples` design the
driver tunes the workflow on ``inner_k`` with one of the seven py tuners, picks
one candidate with a :class:`SelectionRule`, finalizes the workflow and calls
:func:`last_fit` on the outer split. The outer metrics are an honest estimate
of the whole tune-then-select procedure, not of one parameter set.

This is nested cross-validation (outer x inner). It is not
``py_rsample.time_series_nested_cv``, which is per-group single-level CV.

R reference: tidymodels/nestedtune ``nested_tune_grid()`` / ``nested_loop()`` /
``nested_fold_fit()`` (``R/nested-tune-grid.R``), the racing, Bayes and
simulated-annealing entry points, and ``check_race_burn_in()``
(``R/checks.R``). R has no random or genetic tuner.

Seeds: with ``seed=s`` the driver runs
``np.random.SeedSequence(s).spawn(n_outer)``; each fold's child is spawned
again into two, and ``int(child.generate_state(1)[0])`` of each gives
``tuning_seed`` and ``outer_fit_seed``. ``np.random.seed(tuning_seed)`` is set
before tuning (and ``seed=tuning_seed`` is passed to the random, bayes,
sim_anneal, genetic and racing tuners; the racing tuners use it for the order
resamples are raced in); ``np.random.seed(outer_fit_seed)`` is set
before the outer ``last_fit``. The caller's global ``np.random`` state is
restored afterwards. With ``seed=None`` nothing is seeded and both seeds are
recorded as ``None``.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import re
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from py_rsample.nested import NestedResamples

from .bayes import tune_bayes
from .genetic import tune_genetic
from .last_fit import _unresolved_tune_labels, last_fit
from .parallel_utils import parallel_map
from .racing import control_race
from .selection import SelectionRule
from .sim_anneal import tune_sim_anneal
from .tune import (
    TuneParameter,
    TuneResults,
    _metric_names,
    _step_field_items,
    finalize_workflow,
    tune_grid,
    tune_random,
)
from .tune_race_anova import tune_race_anova
from .tune_race_win_loss import tune_race_win_loss

TUNERS = {"grid", "random", "bayes", "race_anova", "race_win_loss", "sim_anneal", "genetic"}

_TUNER_FUNCTIONS: Dict[str, Callable[..., TuneResults]] = {
    "grid": tune_grid,
    "random": tune_random,
    "bayes": tune_bayes,
    "race_anova": tune_race_anova,
    "race_win_loss": tune_race_win_loss,
    "sim_anneal": tune_sim_anneal,
    "genetic": tune_genetic,
}
_SEEDED_TUNERS = {"random", "bayes", "race_anova", "race_win_loss", "sim_anneal", "genetic"}
_RACE_TUNERS = {"race_anova", "race_win_loss"}
# Arguments the driver owns; passing them in tuner_args would be ambiguous.
_RESERVED_TUNER_ARGS = {"workflow", "resamples", "metrics", "seed", "n_jobs"}
_FIT_RESAMPLES = "fit_resamples"
_STAGES = ("inner_tune", "select", "outer_fit")
_NOTE_COLUMNS = ["stage", "type", "message"]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedFoldRecord:
    """What happened on one outer fold.

    Attributes:
        outer_id: Id of the outer split.
        completed: ``False`` when tuning, selection or the outer fit failed.
        selected: Parameters the selection rule picked (``{}`` if the fold
            failed or nothing was tuned).
        outer_metrics: ``metric``/``value`` rows from the outer ``last_fit``.
        outer_predictions: Assessment-set predictions from the outer fit.
        inner: The fold's ``TuneResults`` (``None`` if tuning did not finish or
            nothing was tuned).
        notes: ``stage`` (``inner_tune``/``select``/``outer_fit``), ``type``
            (``error``/``warning``) and ``message`` rows.
        tuning_seed: Seed used for the inner tuning run, or ``None``.
        outer_fit_seed: Seed used around the outer ``last_fit``, or ``None``.
        elapsed_s: Wall-clock seconds spent on the fold.
    """

    outer_id: str
    completed: bool
    selected: Dict[str, Any]
    outer_metrics: pd.DataFrame
    outer_predictions: pd.DataFrame
    inner: Optional[TuneResults]
    notes: pd.DataFrame
    tuning_seed: Optional[int]
    outer_fit_seed: Optional[int]
    elapsed_s: float


@dataclass(frozen=True)
class NestedTuneResults:
    """Per-fold records of a nested tuning run.

    Attributes:
        folds: One :class:`NestedFoldRecord` per outer split, in outer order.
        resamples: The :class:`py_rsample.NestedResamples` design.
        workflow: The workflow that was tuned (with its ``tune()`` placeholders).
        procedure: ``tuner``, ``tuner_args``, ``select`` (``asdict`` of the
            :class:`SelectionRule`), ``metrics`` (names), ``metric_set`` (the
            metric object the run was given), ``seed``, ``inner_n_jobs``,
            ``inside`` (the design's inner resampling spec,
            ``{"constructor": name, "kwargs": dict}``) and
            ``workflow_identity`` (see :func:`nested_final_fit`). Everything
            :func:`nested_final_fit` needs to replay the procedure on all rows.
    """

    folds: Tuple[NestedFoldRecord, ...]
    resamples: NestedResamples
    workflow: Any
    procedure: Dict[str, Any]

    def __len__(self) -> int:
        return len(self.folds)

    @property
    def outer_ids(self) -> List[str]:
        return [f.outer_id for f in self.folds]

    @property
    def completed(self) -> List[bool]:
        return [f.completed for f in self.folds]

    # -- readers ------------------------------------------------------------
    #
    # Every reader except ``collect_notes`` raises ``ValueError`` when no outer
    # fold completed and warns once (``UserWarning``) when some did not; the
    # rows then describe the folds that ran, not the design that was asked for.
    # ``collect_notes`` does neither, because notes are how a failure is
    # diagnosed (as R's ``collect_notes.nested_results()``).

    def collect_metrics(
        self, summarize: bool = True, weights: Optional[Mapping[str, float]] = None
    ) -> pd.DataFrame:
        """Outer-fold metrics: the estimate of the whole tune-then-select procedure.

        Args:
            summarize: ``True`` gives one row per ``metric`` with ``mean``,
                ``n``, ``std_err`` and ``std`` over the completed folds
                (``std`` uses ``ddof=1``; ``std_err = std / sqrt(n)``). Folds
                whose value is NaN are dropped and not counted in ``n``.
                ``False`` gives one row per (``outer_id``, ``metric``) with
                ``value`` (plus ``weight`` when ``weights`` is given).
            weights: Optional ``{outer_id: weight}``. Every completed fold needs
                a non-negative weight; an id that is not an outer fold raises.
                ``mean`` is then the weighted mean, ``std`` the unbiased
                weighted standard deviation (R ``stats::cov.wt``) and
                ``std_err = std / sqrt(max(n_eff, 1))`` with effective sample
                size ``n_eff = sum(w)**2 / sum(w**2)``, as tune 2.1's weighted
                ``estimate_tune_results()``.

        Note:
            This reports ``std_err``, as R's ``collect_metrics.nested_results()``
            does. ``WorkflowSetResults.collect_metrics(summarize=True)`` reports
            ``std`` instead. With 3-5 outer folds the standard error is itself
            very noisy.
        """
        done = self._completed_folds("summary")
        w = _check_weights(weights, self.outer_ids, [f.outer_id for f in done])
        frames = []
        for f in done:
            m = f.outer_metrics[["metric", "value"]].copy()
            m.insert(0, "outer_id", f.outer_id)
            if w is not None:
                m["weight"] = w[f.outer_id]
            frames.append(m)
        cols = ["outer_id", "metric", "value"] + (["weight"] if w is not None else [])
        per_fold = (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols))[
            cols
        ]
        if not summarize:
            return per_fold
        rows = []
        for metric in pd.unique(per_fold["metric"]):
            sub = per_fold[(per_fold["metric"] == metric) & per_fold["value"].notna()]
            vals = sub["value"].to_numpy(dtype=float)
            if w is None:
                rows.append(_summarize_unweighted(metric, vals))
            else:
                rows.append(_summarize_weighted(metric, vals, sub["weight"].to_numpy(float)))
        return pd.DataFrame(rows, columns=["metric", "mean", "n", "std_err", "std"])

    def collect_selections(self) -> pd.DataFrame:
        """One row per completed fold: what the selection rule picked.

        Columns: ``outer_id``, one column per tuned parameter (union over folds,
        first-seen order; NaN where a fold has no value), then ``metric`` (the
        selection metric) and ``mean`` (the selected candidate's inner mean of
        that metric over the inner resamples). ``metric``/``mean`` are omitted
        for an untuned run (``nested_fit_resamples``).
        """
        done = self._completed_folds("table")
        params = _param_union([f.selected for f in done])
        rule = self.procedure.get("select")
        rows = []
        for f in done:
            row: Dict[str, Any] = {"outer_id": f.outer_id}
            for p in params:
                row[p] = f.selected.get(p, np.nan)
            if rule is not None:
                row["metric"] = rule.get("metric")
                row["mean"] = _selected_inner_mean(f, rule.get("metric"))
            rows.append(row)
        cols = ["outer_id"] + params + (["metric", "mean"] if rule is not None else [])
        return pd.DataFrame(rows, columns=cols)

    def collect_inner_metrics(self) -> pd.DataFrame:
        """Each completed fold's ``TuneResults.collect_metrics()``, stacked.

        ``outer_id`` comes first. ``.config`` labels are prefixed with
        ``"<outer_id>_"`` because a candidate label means something only within
        its own fold (``config_001`` of one fold is not ``config_001`` of
        another). The tuned parameter values are joined on from each fold's
        grid when the metrics table does not already carry them.
        """
        done = self._completed_folds("table")
        frames = []
        for f in done:
            if f.inner is None:
                continue
            m = f.inner.collect_metrics()
            grid = getattr(f.inner, "grid", None)
            if (
                isinstance(grid, pd.DataFrame)
                and ".config" in m.columns
                and ".config" in grid.columns
            ):
                extra = [c for c in grid.columns if c != ".config" and c not in m.columns]
                if extra:
                    lookup = grid[[".config"] + extra].drop_duplicates(".config")
                    m = m.merge(lookup, on=".config", how="left")
            if ".config" in m.columns:
                m[".config"] = f.outer_id + "_" + m[".config"].astype(str)
            m.insert(0, "outer_id", f.outer_id)
            frames.append(m)
        if not frames:
            return pd.DataFrame(columns=["outer_id", "metric", "value", ".resample", ".config"])
        return pd.concat(frames, ignore_index=True)

    def collect_predictions(self) -> pd.DataFrame:
        """Outer assessment-set predictions of every completed fold, ``outer_id`` first.

        Each assessment row of a time-series or vfold outer design appears once,
        so no averaging is done (``summarize=`` is not offered).
        """
        done = self._completed_folds("table")
        frames = []
        for f in done:
            p = f.outer_predictions.copy()
            p.insert(0, "outer_id", f.outer_id)
            frames.append(p)
        if not frames:
            return pd.DataFrame(columns=["outer_id"])
        return pd.concat(frames, ignore_index=True)

    def collect_notes(self) -> pd.DataFrame:
        """``outer_id``, ``stage``, ``type``, ``message`` for every fold, failed ones included."""
        frames = []
        for f in self.folds:
            if f.notes is None or f.notes.empty:
                continue
            n = f.notes.copy()
            n.insert(0, "outer_id", f.outer_id)
            frames.append(n)
        cols = ["outer_id"] + _NOTE_COLUMNS
        if not frames:
            return pd.DataFrame(columns=cols)
        out = pd.concat(frames, ignore_index=True)
        return out[cols + [c for c in out.columns if c not in cols]]

    def agreement(self) -> pd.DataFrame:
        """How often the completed folds chose the same parameter combination.

        One row per distinct combination: the parameter columns, ``n`` (folds)
        and ``prop`` (``n`` / completed folds), sorted by ``n`` descending with
        ties in first-seen fold order. A parameter a fold did not select is NaN
        and counts as its own value. Continuous parameters (random or bayes
        ``penalty``) will usually show every fold distinct; binning is the
        caller's job. A tuned parameter named ``n`` or ``prop`` raises.
        """
        done = self._completed_folds("table")
        return _agreement_table([f.selected for f in done])

    def extract_procedure(self) -> Dict[str, Any]:
        """The recorded tuning procedure (a copy; see :func:`extract_procedure`)."""
        return _copy_containers(self.procedure)

    def _completed_folds(self, noun: str) -> List[NestedFoldRecord]:
        done = [f for f in self.folds if f.completed]
        if not done:
            raise ValueError(
                f"Cannot build this {noun}: no outer fold completed. "
                "See collect_notes() for what went wrong."
            )
        failed = [f.outer_id for f in self.folds if not f.completed]
        if failed:
            warnings.warn(
                f"This {noun} covers {len(done)} of {len(self.folds)} outer folds; "
                f"failed: {', '.join(failed)}. It describes the folds that ran, not the "
                "design that was requested.",
                UserWarning,
                stacklevel=3,
            )
        return done


# ---------------------------------------------------------------------------
# Reader helpers
# ---------------------------------------------------------------------------


def _param_union(selections: Sequence[Mapping[str, Any]]) -> List[str]:
    params: List[str] = []
    for s in selections:
        for p in s:
            if p not in params:
                params.append(p)
    return params


def _agreement_table(selections: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Tabulate selected parameter combinations (see ``NestedTuneResults.agreement``)."""
    params = _param_union(selections)
    clash = [p for p in params if p in ("n", "prop")]
    if clash:
        raise ValueError(
            f"agreement() cannot tabulate a parameter named {clash[0]!r}: the table's "
            "count columns are 'n' and 'prop'. Give the parameter another name."
        )
    if not params:
        return pd.DataFrame({"n": pd.Series(dtype=int), "prop": pd.Series(dtype=float)})
    stacked = pd.DataFrame(
        [{p: s.get(p, np.nan) for p in params} for s in selections], columns=params
    )
    # groupby(sort=False) keeps first appearance (DataFrame.value_counts(sort=False)
    # orders by key on pandas 3); dropna=False makes NaN one value of its own.
    counts = stacked.groupby(params, dropna=False, sort=False).size().reset_index(name="n")
    counts = counts.sort_values("n", ascending=False, kind="stable").reset_index(drop=True)
    counts["prop"] = counts["n"] / len(selections)
    return counts[params + ["n", "prop"]]


def _check_weights(
    weights: Optional[Mapping[str, float]], all_ids: List[str], completed_ids: List[str]
) -> Optional[Dict[str, float]]:
    if weights is None:
        return None
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping {outer_id: weight}")
    unknown = [k for k in weights if k not in all_ids]
    if unknown:
        raise ValueError(f"weights name unknown outer fold id(s): {unknown}")
    missing = [k for k in completed_ids if k not in weights]
    if missing:
        raise ValueError(f"weights has no weight for completed outer fold(s): {missing}")
    out = {}
    for k, v in weights.items():
        v = float(v)
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"weights must be finite and non-negative; got {k!r}: {v}")
        out[k] = v
    return out


def _summarize_unweighted(metric: str, vals: np.ndarray) -> Dict[str, Any]:
    n = len(vals)
    mean = float(np.mean(vals)) if n else np.nan
    std = float(np.std(vals, ddof=1)) if n > 1 else np.nan
    return {
        "metric": metric,
        "mean": mean,
        "n": n,
        "std_err": std / np.sqrt(n) if n > 1 else np.nan,
        "std": std,
    }


def _summarize_weighted(metric: str, vals: np.ndarray, w: np.ndarray) -> Dict[str, Any]:
    n = len(vals)
    total = float(w.sum()) if n else 0.0
    if n == 0 or total <= 0:
        return {"metric": metric, "mean": np.nan, "n": n, "std_err": np.nan, "std": np.nan}
    p = w / total
    mean = float(np.sum(p * vals))
    denom = 1.0 - float(np.sum(p**2))
    std = float(np.sqrt(np.sum(p * (vals - mean) ** 2) / denom)) if denom > 0 else np.nan
    n_eff = total**2 / float(np.sum(w**2))
    return {
        "metric": metric,
        "mean": mean,
        "n": n,
        "std_err": std / np.sqrt(max(n_eff, 1.0)),
        "std": std,
    }


def _values_match(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        if pd.isna(a) and pd.isna(b):
            return True
        return bool(np.isclose(float(a), float(b), rtol=1e-12, atol=0.0))
    if pd.api.types.is_scalar(a) and pd.isna(a) and pd.api.types.is_scalar(b) and pd.isna(b):
        return True
    return a == b


def _selected_inner_mean(fold: NestedFoldRecord, metric: Optional[str]) -> float:
    """Inner mean of ``metric`` for the candidate the fold selected (NaN if unmatched)."""
    inner = fold.inner
    if inner is None or metric is None or not fold.selected:
        return np.nan
    grid = getattr(inner, "grid", None)
    m = inner.metrics
    if not isinstance(grid, pd.DataFrame) or ".config" not in grid.columns:
        return np.nan
    if any(p not in grid.columns for p in fold.selected):
        return np.nan
    configs = [
        row[".config"]
        for _, row in grid.iterrows()
        if all(_values_match(row[p], v) for p, v in fold.selected.items())
    ]
    if not configs or ".config" not in m.columns:
        return np.nan
    rows = m[m[".config"] == configs[0]]
    if "metric" in m.columns:
        vals = rows.loc[rows["metric"] == metric, "value"]
    elif metric in m.columns:
        vals = rows[metric]
    else:
        return np.nan
    return float(vals.mean()) if len(vals) else np.nan


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def nested_tune(
    workflow,
    resamples: NestedResamples,
    *,
    tuner: str = "grid",
    tuner_args: Optional[dict] = None,
    metrics=None,
    select: Optional[SelectionRule] = None,
    seed: Optional[int] = None,
    n_jobs: Optional[int] = None,
    inner_n_jobs: Optional[int] = None,
    on_fold_error: Literal["record", "raise"] = "record",
    verbose: bool = False,
) -> NestedTuneResults:
    """Tune on every inner rset and score the selection on its outer split.

    Args:
        workflow: Unfitted workflow with at least one ``tune()`` placeholder.
        resamples: A :class:`py_rsample.NestedResamples` design. Its nested
            checks are re-run (raising) before any fit.
        tuner: One of :data:`TUNERS`.
        tuner_args: Passed unchanged to the tuner (``grid=``, ``param_info=``,
            ``size=``, ``control=``, ``initial=``, ...). ``metrics``, ``seed``
            and ``n_jobs`` are owned by the driver and rejected here.
        metrics: Metric set for both the inner tuning and the outer fit.
        select: How a candidate is chosen per fold. Defaults to
            ``SelectionRule("best", metric=<first metric>)``.
        seed: Master seed. Per-fold ``tuning_seed``/``outer_fit_seed`` are
            derived from it (see the module docstring) and recorded.
        n_jobs: Outer-fold parallelism (loky via ``parallel_map``).
        inner_n_jobs: ``n_jobs`` for the inner tuner. Defaults to 1 so the two
            levels do not oversubscribe the machine.
        on_fold_error: ``"record"`` marks a fold whose tuning, selection or
            outer fit raised as ``completed=False``, keeps going and warns once
            at the end; ``"raise"`` propagates the first error.
        verbose: Print one line per fold.

    Returns:
        :class:`NestedTuneResults` with one record per outer split.

    Raises:
        TypeError: ``resamples`` is not a ``NestedResamples``.
        ValueError: unknown tuner, reserved ``tuner_args``, a workflow with no
            ``tune()`` placeholder, an invalid design, or (racing tuners) an
            inner rset with no more splits than ``control.burn_in``. All are
            raised before any model is fit.
    """
    if tuner not in TUNERS:
        raise ValueError(f"tuner must be one of {sorted(TUNERS)}, got {tuner!r}")
    tuner_args = dict(tuner_args or {})
    reserved = sorted(_RESERVED_TUNER_ARGS & set(tuner_args))
    if reserved:
        raise ValueError(
            f"tuner_args may not contain {reserved}: nested_tune sets metrics=, seed= "
            "(per-fold, from the master seed) and n_jobs= (inner_n_jobs=) itself."
        )
    _check_common(resamples, select, on_fold_error, seed)
    if not _unresolved_tune_labels(workflow):
        raise ValueError(
            "nested_tune() needs a workflow with at least one tune() placeholder. "
            "Use nested_fit_resamples() to score an untuned workflow."
        )
    if tuner in _RACE_TUNERS:
        _check_race_burn_in(resamples, tuner_args.get("control"))
    return _run(
        workflow,
        resamples,
        tuner=tuner,
        tuner_args=tuner_args,
        metrics=metrics,
        select=select,
        seed=seed,
        n_jobs=n_jobs,
        inner_n_jobs=inner_n_jobs,
        on_fold_error=on_fold_error,
        verbose=verbose,
    )


def nested_fit_resamples(
    workflow,
    resamples: NestedResamples,
    *,
    metrics=None,
    seed: Optional[int] = None,
    n_jobs: Optional[int] = None,
    on_fold_error: Literal["record", "raise"] = "record",
) -> NestedTuneResults:
    """Fit an untuned workflow on every outer split; the inner level is unused.

    The result has the same shape as :func:`nested_tune`'s, so a tuned and an
    untuned workflow can be compared on the same outer splits. ``selected`` is
    ``{}``, ``inner`` and ``tuning_seed`` are ``None``.

    Raises:
        ValueError: the workflow still has ``tune()`` placeholders.
    """
    _check_common(resamples, None, on_fold_error, seed)
    unresolved = _unresolved_tune_labels(workflow)
    if unresolved:
        raise ValueError(
            "nested_fit_resamples() needs a workflow without tune() placeholders "
            f"(found {', '.join(unresolved)}). Use nested_tune() to tune them."
        )
    return _run(
        workflow,
        resamples,
        tuner=_FIT_RESAMPLES,
        tuner_args={},
        metrics=metrics,
        select=None,
        seed=seed,
        n_jobs=n_jobs,
        inner_n_jobs=None,
        on_fold_error=on_fold_error,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# Named wrappers (each keeps its tuner's own keyword arguments)
# ---------------------------------------------------------------------------

_DRIVER_KWARGS = {
    "metrics",
    "select",
    "seed",
    "n_jobs",
    "inner_n_jobs",
    "on_fold_error",
    "verbose",
}


def _wrap(workflow, resamples, tuner: str, named: dict, kw: dict) -> NestedTuneResults:
    driver = {k: kw.pop(k) for k in list(kw) if k in _DRIVER_KWARGS}
    tuner_args = {k: v for k, v in named.items() if v is not None}
    tuner_args.update(kw)
    return nested_tune(workflow, resamples, tuner=tuner, tuner_args=tuner_args, **driver)


def nested_tune_grid(workflow, resamples, *, grid=None, param_info=None, **kw):
    """Nested :func:`tune_grid`. Driver options (``metrics``, ``select``,
    ``seed``, ``n_jobs``, ``inner_n_jobs``, ``on_fold_error``, ``verbose``) go
    to :func:`nested_tune`; any other keyword goes to ``tune_grid``."""
    return _wrap(workflow, resamples, "grid", {"grid": grid, "param_info": param_info}, kw)


def nested_tune_random(workflow, resamples, *, param_info=None, size=20, **kw):
    """Nested :func:`tune_random`; ``seed=`` is the master seed."""
    return _wrap(workflow, resamples, "random", {"param_info": param_info, "size": size}, kw)


def nested_tune_bayes(workflow, resamples, *, param_info, control=None, **kw):
    """Nested :func:`tune_bayes`; ``seed=`` is the master seed."""
    return _wrap(workflow, resamples, "bayes", {"param_info": param_info, "control": control}, kw)


def nested_tune_race_anova(workflow, resamples, *, grid=None, param_info=None, control=None, **kw):
    """Nested :func:`tune_race_anova`. Every inner rset needs more splits than
    ``control.burn_in``; this is checked before any fit. ``seed=`` is the
    master seed; it also fixes the order each fold's resamples are raced in."""
    named = {"grid": grid, "param_info": param_info, "control": control}
    return _wrap(workflow, resamples, "race_anova", named, kw)


def nested_tune_race_win_loss(
    workflow, resamples, *, grid=None, param_info=None, control=None, **kw
):
    """Nested :func:`tune_race_win_loss`. Every inner rset needs more splits
    than ``control.burn_in``; this is checked before any fit. ``seed=`` is the
    master seed; it also fixes the order each fold's resamples are raced in."""
    named = {"grid": grid, "param_info": param_info, "control": control}
    return _wrap(workflow, resamples, "race_win_loss", named, kw)


def nested_tune_sim_anneal(workflow, resamples, *, param_info, initial=None, control=None, **kw):
    """Nested :func:`tune_sim_anneal`. ``initial`` is a parameter dict (py), not
    a count as in R; ``seed=`` is the master seed."""
    named = {"param_info": param_info, "initial": initial, "control": control}
    return _wrap(workflow, resamples, "sim_anneal", named, kw)


def nested_tune_genetic(workflow, resamples, *, param_info, control=None, **kw):
    """Nested :func:`tune_genetic`; ``seed=`` is the master seed."""
    named = {"param_info": param_info, "control": control}
    return _wrap(workflow, resamples, "genetic", named, kw)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _check_common(resamples, select, on_fold_error, seed) -> None:
    if not isinstance(resamples, NestedResamples):
        raise TypeError(
            "resamples must be a NestedResamples from py_rsample.nested_resamples(), "
            f"got {type(resamples).__name__}"
        )
    if on_fold_error not in ("record", "raise"):
        raise ValueError(f"on_fold_error must be 'record' or 'raise', got {on_fold_error!r}")
    if select is not None and not isinstance(select, SelectionRule):
        raise TypeError(f"select must be a SelectionRule, got {type(select).__name__}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise ValueError(f"seed must be an int or None, got {seed!r}")
    if len(resamples) == 0:
        raise ValueError("resamples has no outer splits")
    resamples.check(validate="raise")


def _check_race_burn_in(resamples: NestedResamples, control) -> None:
    """Every inner rset must have more splits than ``burn_in`` (as the racers require)."""
    burn_in = control_race().burn_in if control is None else getattr(control, "burn_in", None)
    if burn_in is None:
        raise ValueError("control for a racing tuner must be a RaceControl from control_race()")
    short = [
        f"{oid} ({len(inner)} inner splits)"
        for oid, inner in zip(resamples.outer_ids, resamples.inner)
        if len(inner) <= burn_in
    ]
    if short:
        raise ValueError(
            f"Racing needs more inner splits than burn_in ({burn_in}), so at least "
            f"{burn_in + 1} per outer fold. Too few in: {', '.join(short)}. Use more inner "
            "splits or lower burn_in via control_race(burn_in=...)."
        )


def _fold_seeds(seed: Optional[int], n: int) -> List[Tuple[Optional[int], Optional[int]]]:
    if seed is None:
        return [(None, None)] * n
    seeds = []
    for child in np.random.SeedSequence(int(seed)).spawn(n):
        tuning, outer_fit = child.spawn(2)
        seeds.append((int(tuning.generate_state(1)[0]), int(outer_fit.generate_state(1)[0])))
    return seeds


def _run(
    workflow,
    resamples: NestedResamples,
    *,
    tuner: str,
    tuner_args: dict,
    metrics,
    select: Optional[SelectionRule],
    seed: Optional[int],
    n_jobs: Optional[int],
    inner_n_jobs: Optional[int],
    on_fold_error: str,
    verbose: bool,
) -> NestedTuneResults:
    metric_names = _metric_names(metrics)
    if tuner != _FIT_RESAMPLES:
        rule = select or SelectionRule("best")
        if rule.metric is None and metric_names:
            rule = rule.with_metric(metric_names[0])
    else:
        rule = None
    seeds = _fold_seeds(seed, len(resamples))
    payloads = [
        (
            workflow,
            outer_split,
            inner,
            oid,
            tuner,
            tuner_args,
            metrics,
            rule,
            t_seed,
            o_seed,
            1 if inner_n_jobs is None else inner_n_jobs,
            on_fold_error,
            verbose,
        )
        for (outer_split, inner), oid, (t_seed, o_seed) in zip(
            resamples, resamples.outer_ids, seeds
        )
    ]

    state = np.random.get_state()
    try:
        records = parallel_map(
            _run_fold,
            payloads,
            n_jobs=1 if n_jobs is None else n_jobs,
            desc="outer folds",
            return_exceptions=False,
        )
    finally:
        np.random.set_state(state)
    # parallel_map keeps input order; re-sort defensively by outer position.
    order = {oid: i for i, oid in enumerate(resamples.outer_ids)}
    records = sorted(records, key=lambda r: order[r.outer_id])

    failed = [r.outer_id for r in records if not r.completed]
    if failed:
        warnings.warn(
            f"{len(failed)} of {len(records)} outer folds failed: {', '.join(failed)}. "
            "See each fold's .notes for what went wrong.",
            UserWarning,
            stacklevel=3,
        )

    procedure = {
        "tuner": tuner,
        "tuner_args": dict(tuner_args),
        "select": dataclasses.asdict(rule) if rule is not None else None,
        "metrics": metric_names,
        "seed": None if seed is None else int(seed),
        "inner_n_jobs": None if tuner == _FIT_RESAMPLES else (inner_n_jobs or 1),
        "metric_set": metrics,
        "inside": _copy_containers(dict(resamples.inside_spec)),
        "workflow_identity": _workflow_identity(workflow),
    }
    return NestedTuneResults(
        folds=tuple(records), resamples=resamples, workflow=workflow, procedure=procedure
    )


def _run_fold(payload) -> NestedFoldRecord:
    (
        workflow,
        outer_split,
        inner,
        oid,
        tuner,
        tuner_args,
        metrics,
        rule,
        tuning_seed,
        outer_fit_seed,
        inner_n_jobs,
        on_fold_error,
        verbose,
    ) = payload
    start = time.perf_counter()
    notes: List[Dict[str, str]] = []
    tune_res: Optional[TuneResults] = None
    selected: Dict[str, Any] = {}
    stage = "inner_tune"
    state = np.random.get_state()
    try:
        if tuner == _FIT_RESAMPLES:
            final_wf = workflow
        else:
            kwargs = dict(tuner_args)
            if tuning_seed is not None:
                np.random.seed(tuning_seed)
                if tuner in _SEEDED_TUNERS:
                    kwargs["seed"] = tuning_seed
            tune_res = _TUNER_FUNCTIONS[tuner](
                workflow, inner, metrics=metrics, n_jobs=inner_n_jobs, **kwargs
            )
            stage = "select"
            selected = dict(rule.select(tune_res))
            final_wf = finalize_workflow(workflow, selected)
        stage = "outer_fit"
        if outer_fit_seed is not None:
            np.random.seed(outer_fit_seed)
        lf = last_fit(final_wf, outer_split, metrics=metrics)
        for _, row in lf.notes.iterrows():
            if row["type"] == "warning":
                notes.append({"stage": "outer_fit", "type": "warning", "message": row["note"]})
        outer_metrics = lf.metrics[["metric", "value"]].reset_index(drop=True)
        outer_predictions = lf.predictions.reset_index(drop=True)
        completed = True
    except Exception as exc:
        if on_fold_error == "raise":
            raise
        notes.append({"stage": stage, "type": "error", "message": f"{type(exc).__name__}: {exc}"})
        completed = False
        selected = {}
        outer_metrics = pd.DataFrame({"metric": pd.Series(dtype=object), "value": []})
        outer_predictions = pd.DataFrame()
    finally:
        np.random.set_state(state)
    elapsed = time.perf_counter() - start
    if verbose:
        status = "completed" if completed else f"failed at {stage}"
        print(f"nested {tuner}: outer fold {oid} {status} in {elapsed:.2f}s")
    return NestedFoldRecord(
        outer_id=oid,
        completed=completed,
        selected=selected,
        outer_metrics=outer_metrics,
        outer_predictions=outer_predictions,
        inner=tune_res,
        notes=pd.DataFrame(notes, columns=_NOTE_COLUMNS),
        tuning_seed=tuning_seed,
        outer_fit_seed=outer_fit_seed,
        elapsed_s=elapsed,
    )


# ---------------------------------------------------------------------------
# Final fit (R nested_final_fit / extract_procedure / workflow identity)
# ---------------------------------------------------------------------------

# Spawn key of the final-fit seed child. Fold children of SeedSequence(seed) use
# spawn keys 0..n_outer-1, so this key never collides with a fold's seeds.
_FINAL_SPAWN_KEY = 2**32 - 1


class NestedWorkflowMismatchError(ValueError):
    """The workflow handed to :func:`nested_final_fit` is not the one the nested run tuned.

    R: ``nestedtune_workflow_mismatch`` (``check_workflow_identity()``).
    """


@dataclass(frozen=True)
class NestedFinalFit:
    """The model to deploy after a nested run: the procedure replayed on all rows.

    Attributes:
        workflow_fit: The fitted, finalized ``WorkflowFit``.
        selected: Parameters the selection rule chose on all rows (``{}`` when
            nothing was tuned).
        tuning: The full-data ``TuneResults`` selection came from (``None``
            when nothing was tuned).
        tuning_seed: Seed set around the full-data tuning run, or ``None``.
        fit_seed: Seed set around the final fit, or ``None``.
        procedure: The procedure that was replayed (as
            :func:`extract_procedure` returns it).

    Do not report the tuning run's metrics as the model's performance: they
    were used to select. Report ``collect_metrics()`` of the nested run, which
    estimates the procedure that produced this model.
    """

    workflow_fit: Any
    selected: Dict[str, Any]
    tuning: Optional[TuneResults]
    tuning_seed: Optional[int]
    fit_seed: Optional[int]
    procedure: Dict[str, Any]

    def predict(self, new_data: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """``WorkflowFit.predict`` of the fitted workflow; ``kwargs`` pass through."""
        return self.workflow_fit.predict(new_data, **kwargs)

    def extract_workflow(self):
        """The fitted ``WorkflowFit``."""
        return self.workflow_fit

    def extract_tune_results(self) -> TuneResults:
        """The full-data tuning run selection came from.

        Its metrics are selection-time quantities (optimistic about this model).

        Raises:
            ValueError: the fit was built from a ``nested_fit_resamples`` run,
                which tunes nothing.
        """
        self._check_tuning_run("extract_tune_results")
        return self.tuning

    def extract_scored_candidates(self) -> pd.DataFrame:
        """The candidate grid the full-data tuning run scored (one row per ``.config``)."""
        self._check_tuning_run("extract_scored_candidates")
        return self.tuning.grid.copy()

    def extract_procedure(self) -> Dict[str, Any]:
        """The replayed procedure (a copy; see :func:`extract_procedure`)."""
        return _copy_containers(self.procedure)

    def _check_tuning_run(self, fn: str) -> None:
        if self.tuning is None:
            raise ValueError(
                f"{fn}() has no tuning run to reach: this fit ran none. It was built "
                "from a nested_fit_resamples() result, which fits the workflow as given. "
                "extract_workflow() returns the fitted workflow and extract_procedure() "
                "the record."
            )


def extract_procedure(x) -> Dict[str, Any]:
    """The tuning procedure recorded on a nested run or a final fit.

    R: ``extract_procedure()``. Returns a copy of the ``procedure`` dict
    (``tuner``, ``tuner_args``, ``metrics``, ``metric_set``, ``select``,
    ``seed``, ``inner_n_jobs``, ``inside``, ``workflow_identity``); nested dicts
    and lists are copied, other values (data frames, metric objects) are shared.
    The dict can be handed to :func:`nested_final_fit` in place of the results.

    Raises:
        TypeError: ``x`` is neither a :class:`NestedTuneResults` nor a
            :class:`NestedFinalFit`.
    """
    if isinstance(x, (NestedTuneResults, NestedFinalFit)):
        return x.extract_procedure()
    raise TypeError(
        f"extract_procedure() has no method for {type(x).__name__}. It answers for a "
        "NestedTuneResults (from nested_tune() or a sibling) or a NestedFinalFit "
        "(from nested_final_fit())."
    )


def nested_final_fit(
    results,
    workflow,
    data: Optional[pd.DataFrame] = None,
    *,
    inside: Optional[Callable[..., Any]] = None,
    n_jobs: Optional[int] = None,
) -> NestedFinalFit:
    """Fit the model to deploy: replay the nested run's procedure on all rows.

    The nested estimate (``results.collect_metrics()``) describes a procedure:
    resample by the inner spec, tune, select, fit. This runs that procedure
    once more with every row in hand. The inner resamples are rebuilt on
    ``data`` from the design's recorded inner spec, tuned with the same tuner,
    ``tuner_args`` and metrics, a candidate is chosen with the same
    :class:`SelectionRule`, and the finalized workflow is fit on ``data``. The
    outer folds and their choices play no part. For a ``nested_fit_resamples``
    run the workflow is only fit on ``data``.

    R: ``nested_final_fit()`` (``R/nested-final-fit.R``).

    Args:
        results: :class:`NestedTuneResults`, or a procedure dict from
            :func:`extract_procedure`.
        workflow: The workflow the nested run tuned (with its ``tune()``
            placeholders). A workflow that differs from the recorded one in its
            preprocessor, model, case weights or postprocessor is refused.
        data: Rows to replay on. Defaults to ``results.resamples.data``;
            required when ``results`` is a procedure dict.
        inside: The inner rset constructor. Needed only when the recorded
            constructor is not a ``py_rsample`` function; its ``__name__`` must
            match the recorded one.
        n_jobs: ``n_jobs`` for the tuner. Defaults to the recorded
            ``inner_n_jobs`` (1).

    Seeds:
        With a recorded ``seed=s``, ``np.random.SeedSequence(s,
        spawn_key=(2**32 - 1,)).spawn(2)`` gives ``tuning_seed`` and
        ``fit_seed`` (``int(child.generate_state(1)[0])``), set with
        ``np.random.seed`` before tuning (and passed as ``seed=`` to the random,
        bayes, sim_anneal, genetic and racing tuners) and before the final fit. The
        caller's ``np.random`` state is restored. With ``seed=None`` nothing is
        seeded.

    Returns:
        :class:`NestedFinalFit`.

    Raises:
        TypeError: ``results`` is neither results nor a procedure dict.
        ValueError: no outer fold completed, ``data`` missing, an unresolvable
            inner constructor, or a leaky rebuilt inner design.
        NestedWorkflowMismatchError: ``workflow`` is not the tuned workflow.
    """
    if isinstance(results, NestedTuneResults):
        if not any(results.completed):
            raise ValueError(
                "results carries no estimate to report a model with: no outer fold "
                f"completed (all {len(results.folds)} failed). See collect_notes()."
            )
        procedure = results.extract_procedure()
        if "workflow_identity" not in procedure:
            procedure["workflow_identity"] = _workflow_identity(results.workflow)
        if "inside" not in procedure:
            procedure["inside"] = _copy_containers(dict(results.resamples.inside_spec))
        if data is None:
            data = results.resamples.data
    elif isinstance(results, Mapping):
        procedure = _copy_containers(dict(results))
        missing = [k for k in ("tuner", "inside", "workflow_identity") if k not in procedure]
        if missing:
            raise ValueError(f"procedure dict is missing {missing}; use extract_procedure().")
        if data is None:
            raise ValueError(
                "data is required when results is a procedure dict: there is no design "
                "to take the rows from."
            )
    else:
        raise TypeError(
            "results must be a NestedTuneResults or a procedure dict from "
            f"extract_procedure(), got {type(results).__name__}"
        )
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"data must be a DataFrame, got {type(data).__name__}")

    _check_workflow_identity(workflow, procedure["workflow_identity"])

    tuner = procedure["tuner"]
    if tuner != _FIT_RESAMPLES and tuner not in TUNERS:
        raise ValueError(f"procedure names an unknown tuner {tuner!r}")
    metrics = procedure.get("metric_set")
    if metrics is None and procedure.get("metrics"):
        metrics = _metric_set_from_names(procedure["metrics"])

    seed = procedure.get("seed")
    tuning_seed, fit_seed = _final_seeds(seed)
    state = np.random.get_state()
    try:
        if tuner == _FIT_RESAMPLES:
            if fit_seed is not None:
                np.random.seed(fit_seed)
            fitted = workflow.fit(data)
            return NestedFinalFit(
                workflow_fit=fitted,
                selected={},
                tuning=None,
                tuning_seed=tuning_seed,
                fit_seed=fit_seed,
                procedure=procedure,
            )

        tuner_args = dict(procedure.get("tuner_args") or {})
        # The tuning seed's scope is "construct the inner resamples and tune"
        # (R D-016): set it before the constructor runs, so an inner design
        # that draws from the global RNG is pinned by the seed rather than by
        # whatever state the caller happened to leave.
        if tuning_seed is not None:
            np.random.seed(tuning_seed)
            if tuner in _SEEDED_TUNERS:
                tuner_args["seed"] = tuning_seed
        inner = _rebuild_inner(procedure["inside"], data, inside)
        if tuner in _RACE_TUNERS:
            _check_final_race_burn_in(inner, tuner_args.get("control"))
        jobs = n_jobs if n_jobs is not None else (procedure.get("inner_n_jobs") or 1)
        tuned = _TUNER_FUNCTIONS[tuner](workflow, inner, metrics=metrics, n_jobs=jobs, **tuner_args)
        select = procedure.get("select")
        rule = SelectionRule(**select) if select is not None else SelectionRule("best")
        names = procedure.get("metrics") or []
        selected = dict(rule.select(tuned, default_metric=names[0] if names else None))
        final_wf = finalize_workflow(workflow, selected)
        if fit_seed is not None:
            np.random.seed(fit_seed)
        fitted = final_wf.fit(data)
    finally:
        np.random.set_state(state)
    return NestedFinalFit(
        workflow_fit=fitted,
        selected=selected,
        tuning=tuned,
        tuning_seed=tuning_seed,
        fit_seed=fit_seed,
        procedure=procedure,
    )


def _final_seeds(seed: Optional[int]) -> Tuple[Optional[int], Optional[int]]:
    if seed is None:
        return None, None
    tuning, fit = np.random.SeedSequence(int(seed), spawn_key=(_FINAL_SPAWN_KEY,)).spawn(2)
    return int(tuning.generate_state(1)[0]), int(fit.generate_state(1)[0])


def _metric_set_from_names(names: Sequence[str]):
    import py_yardstick

    fns = []
    for name in names:
        fn = getattr(py_yardstick, name, None)
        if not callable(fn):
            raise ValueError(
                f"procedure names metric {name!r}, which is not a py_yardstick function; "
                "add the metric set as procedure['metric_set']."
            )
        fns.append(fn)
    return py_yardstick.metric_set(*fns)


def _rebuild_inner(inside_spec: Mapping[str, Any], data: pd.DataFrame, inside) -> Any:
    """Build the inner rset on all rows from the recorded spec (R ``eval_inside_spec``)."""
    name = inside_spec.get("constructor")
    kwargs = dict(inside_spec.get("kwargs") or {})
    if inside is not None:
        if not callable(inside):
            raise TypeError(f"inside must be callable, got {type(inside).__name__}")
        given = getattr(inside, "__name__", repr(inside))
        if given != name:
            raise ValueError(
                f"inside is {given!r} but the design's inner constructor was {name!r}. "
                "Pass the constructor the nested run used."
            )
        ctor = inside
    else:
        import py_rsample

        ctor = getattr(py_rsample, name, None) if isinstance(name, str) else None
        if not callable(ctor):
            raise ValueError(
                f"The design's inner constructor {name!r} is not a py_rsample function, so "
                "it cannot be rebuilt by name. Pass it as inside=<the function>."
            )
    try:
        inner = ctor(data, **kwargs)
    except Exception as exc:
        raise ValueError(
            f"The design's inner constructor {name!r} failed on all {len(data)} rows: {exc}"
        ) from exc
    splits = list(inner)
    if not splits:
        raise ValueError(f"The design's inner constructor {name!r} gave no splits on all rows.")
    shared = []
    for i, rs in enumerate(splits):
        sp = getattr(rs, "split", rs)
        in_id = np.asarray(getattr(sp, "in_id", []))
        out_id = np.asarray(getattr(sp, "out_id", []))
        if np.intersect1d(in_id, out_id).size:
            shared.append(str(getattr(sp, "id", i)))
    if shared:
        raise ValueError(
            "The design's inner resampling spec gave splits whose analysis and assessment "
            f"sets share rows on all rows: {', '.join(shared)}."
        )
    return inner


def _check_final_race_burn_in(inner, control) -> None:
    burn_in = control_race().burn_in if control is None else getattr(control, "burn_in", None)
    if burn_in is None:
        raise ValueError("control for a racing tuner must be a RaceControl from control_race()")
    if len(inner) <= burn_in:
        raise ValueError(
            f"Racing needs more inner splits than burn_in ({burn_in}); the inner design "
            f"rebuilt on all rows has {len(inner)}."
        )


# -- workflow identity (R/workflow-identity.R) -------------------------------

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_AUTO_TUNE_ID = re.compile(r"tune_\d+")


_MAX_DEPARSE_DEPTH = 8


def _deparse(x: Any, _depth: int = 0) -> Any:
    """A comparable, address-free description of a setting (R ``deparse_one``).

    Callables are described by what they compute, not only their name: a
    selector object by its factory and arguments, a ``functools.partial`` by
    its function and bound arguments, a plain function by its qualified name,
    bytecode, constants, defaults and closure values. Two ``one_of("x1")``
    built separately are equal; ``one_of("x1")`` and ``one_of("x2")`` are not.
    """
    if _depth > _MAX_DEPARSE_DEPTH:
        return _ADDRESS.sub("", repr(x))
    d = _depth + 1
    if isinstance(x, TuneParameter):
        # tune() with no id gets "tune_<object address>"; that is not a setting.
        if isinstance(x.id, str) and _AUTO_TUNE_ID.fullmatch(x.id):
            return "tune()"
        return f"tune(id={x.id!r})"
    if x is None or isinstance(x, (bool, str)):
        return repr(x)
    if isinstance(x, (int, float, np.number)):
        return repr(x.item() if isinstance(x, np.generic) else x)
    if isinstance(x, Mapping):
        return {str(k): _deparse(v, d) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_deparse(v, d) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted(repr(v) for v in x)
    if isinstance(x, np.ndarray):
        return [_deparse(v, d) for v in x.tolist()]
    if isinstance(x, pd.DataFrame):
        return {
            "DataFrame": list(map(str, x.columns)),
            "hash": int(pd.util.hash_pandas_object(x, index=True).sum()),
        }
    if isinstance(x, pd.Series):
        return {"Series": str(x.name), "hash": int(pd.util.hash_pandas_object(x).sum())}
    fields = getattr(x, "__dataclass_fields__", None)
    if fields and not isinstance(x, type):
        return {
            "type": type(x).__name__,
            "fields": {name: _deparse(getattr(x, name, None), d) for name in fields},
        }
    if callable(x):
        return _deparse_callable(x, d)
    return _ADDRESS.sub("", repr(x))


def _deparse_callable(x: Any, d: int) -> Any:
    factory = getattr(x, "_factory", None)
    if factory is not None and hasattr(x, "_args") and hasattr(x, "_kwargs"):
        # py_recipes selector (_PicklableSelector): the factory and its arguments.
        return {
            "selector": _qualname(factory),
            "args": _deparse(list(x._args or ()), d),
            "kwargs": _deparse(dict(x._kwargs or {}), d),
        }
    if isinstance(x, functools.partial):
        return {
            "partial": _deparse(x.func, d),
            "args": _deparse(list(x.args), d),
            "kwargs": _deparse(dict(x.keywords or {}), d),
        }
    out: Dict[str, Any] = {"callable": _qualname(x)}
    code = getattr(x, "__code__", None)
    if code is not None:
        out["code"] = hashlib.sha256(code.co_code).hexdigest()
        out["consts"] = [
            _deparse(c, d) if not hasattr(c, "co_code") else hashlib.sha256(c.co_code).hexdigest()
            for c in code.co_consts
        ]
        out["names"] = list(code.co_names)
        if getattr(x, "__defaults__", None):
            out["defaults"] = _deparse(list(x.__defaults__), d)
        if getattr(x, "__kwdefaults__", None):
            out["kwdefaults"] = _deparse(dict(x.__kwdefaults__), d)
        closure = getattr(x, "__closure__", None) or ()
        cells = []
        for name, cell in zip(code.co_freevars, closure):
            try:
                cells.append([name, _deparse(cell.cell_contents, d)])
            except ValueError:  # empty cell
                cells.append([name, None])
        if cells:
            out["closure"] = cells
    for a in ("role", "mode"):
        if isinstance(getattr(x, a, None), str):
            out[a] = repr(getattr(x, a))
    return out


def _qualname(x: Any) -> str:
    return f"{getattr(x, '__module__', '')}.{getattr(x, '__qualname__', type(x).__name__)}"


_FORMULA_TOKENS = re.compile(r"(`[^`]*`|'[^']*'|\"[^\"]*\")|\s+")


def _normalize_formula(formula: str) -> str:
    """Drop whitespace outside backticks/quotes: ``y~x1+x2`` equals ``y ~ x1 + x2``."""
    return _FORMULA_TOKENS.sub(lambda m: m.group(1) or "", formula)


def _step_settings(step) -> List[Tuple[str, Any]]:
    """A recipe step's settings: dataclass fields, else its public attributes; never ``id``."""
    items = list(_step_field_items(step))
    if not items:
        attrs = vars(step) if hasattr(step, "__dict__") else {}
        items = sorted(
            ((k, v) for k, v in attrs.items() if not k.startswith("_")), key=lambda kv: kv[0]
        )
    return [(k, v) for k, v in items if k != "id"]


def _workflow_identity(wf) -> Dict[str, Any]:
    """What makes a workflow the one a nested run tuned (R ``workflow_identity``).

    Model: ``model_type``, ``engine``, ``mode``, ``args`` and ``date_col``.
    Preprocessor: the whitespace-normalised formula, or a recipe's formula,
    roles and steps (type plus every dataclass field except ``id``; the template
    data are not part of it). Case weights, postprocessor and expected signs
    are added when set. Names (``model_name``) are not part of it.
    """
    spec = getattr(wf, "spec", None)
    model: Optional[Dict[str, Any]] = None
    if spec is not None:
        args = getattr(spec, "args", None) or {}
        model = {
            "model_type": getattr(spec, "model_type", type(spec).__name__),
            "engine": getattr(spec, "engine", None),
            "mode": getattr(spec, "mode", None),
            "args": _deparse(dict(args)),
            "date_col": getattr(spec, "date_col", None),
        }
    pre = getattr(wf, "preprocessor", None)
    if pre is None:
        preprocessor: Dict[str, Any] = {"kind": "none"}
    elif isinstance(pre, str):
        preprocessor = {"kind": "formula", "formula": _normalize_formula(pre)}
    elif isinstance(getattr(pre, "steps", None), (list, tuple)):
        formula = getattr(pre, "formula", None)
        preprocessor = {
            "kind": "recipe",
            "formula": _normalize_formula(formula) if isinstance(formula, str) else None,
            "roles": _deparse(getattr(pre, "roles", None) or {}),
            "steps": [
                {
                    "type": type(step).__name__,
                    "settings": {name: _deparse(value) for name, value in _step_settings(step)},
                }
                for step in pre.steps
            ],
        }
    else:
        preprocessor = {"kind": type(pre).__name__, "value": _deparse(pre)}
    ident: Dict[str, Any] = {"model": model, "preprocessor": preprocessor}
    if getattr(wf, "case_weights", None) is not None:
        ident["case_weights"] = wf.case_weights
    if getattr(wf, "post", None) is not None:
        ident["postprocessor"] = _deparse(wf.post)
    signs = getattr(wf, "expected_signs", None)
    if signs:
        ident["expected_signs"] = _deparse(dict(signs))
    return ident


def _kind_label(pre: Optional[Mapping[str, Any]]) -> str:
    kind = (pre or {}).get("kind")
    return {"formula": "a formula", "recipe": "a recipe", "none": "no preprocessor"}.get(
        kind, f"a {kind}"
    )


def _identity_difference(recorded: Mapping[str, Any], given: Mapping[str, Any]) -> str:
    rp, gp = recorded.get("preprocessor"), given.get("preprocessor")
    if (rp or {}).get("kind") != (gp or {}).get("kind"):
        return (
            f"The preprocessor differs: {_kind_label(rp)} was recorded, and "
            f"{_kind_label(gp)} was given."
        )
    if rp != gp:
        keys = [k for k in sorted(set(rp) | set(gp)) if rp.get(k) != gp.get(k)]
        return (
            f"The preprocessor differs in {', '.join(keys)}: recorded "
            f"{ {k: rp.get(k) for k in keys} }, given { {k: gp.get(k) for k in keys} }."
        )
    rm, gm = recorded.get("model") or {}, given.get("model") or {}
    if rm != gm:
        keys = [k for k in sorted(set(rm) | set(gm)) if rm.get(k) != gm.get(k)]
        detail = "; ".join(f"{k}: recorded {rm.get(k)!r}, given {gm.get(k)!r}" for k in keys)
        return f"The model differs ({detail})."
    keys = [k for k in sorted(set(recorded) | set(given)) if recorded.get(k) != given.get(k)]
    return "The workflow differs in " + ", ".join(keys) + "."


def _check_workflow_identity(workflow, recorded: Mapping[str, Any]) -> None:
    given = _workflow_identity(workflow)
    if given == recorded:
        return
    raise NestedWorkflowMismatchError(
        "workflow is not the workflow the nested run in results was built around. "
        f"{_identity_difference(recorded, given)} Hand over the workflow the nested run "
        "was built around."
    )


def _copy_containers(x: Any) -> Any:
    """Copy nested dicts and lists; share every other value (frames, metric objects)."""
    if isinstance(x, dict):
        return {k: _copy_containers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_copy_containers(v) for v in x]
    return x


__all__ = [
    "TUNERS",
    "NestedFoldRecord",
    "NestedTuneResults",
    "NestedFinalFit",
    "NestedWorkflowMismatchError",
    "nested_final_fit",
    "extract_procedure",
    "nested_tune",
    "nested_tune_grid",
    "nested_tune_random",
    "nested_tune_bayes",
    "nested_tune_race_anova",
    "nested_tune_race_win_loss",
    "nested_tune_sim_anneal",
    "nested_tune_genetic",
    "nested_fit_resamples",
]
