"""
Per-group (panel) nested tuning.

:func:`nested_tune_per_group` splits a stacked panel by ``group_col`` and, for
every series, builds a :func:`py_rsample.nested_resamples` design on that
series' rows alone and runs :func:`py_tune.nested_tune` on it. A fold never
mixes series, and there is no pooled fallback: a group that is too short, or
whose design cannot hold at least 2 outer and 2 inner splits, is skipped and
listed in ``skipped`` with the reason. Another group's rows never reach its
tuning. This matches ``fit_nested(..., allow_pooled_fallback=False)``.

Grouping is orchestration, so it lives here (Layer 8); ``py_tune`` stays
group-agnostic.

Seeds: with ``seed=s`` the driver runs
``np.random.SeedSequence(s).spawn(n_groups)`` over **all** groups in sorted
order (skipped ones included, so one group's seed never depends on whether
another was skipped) and passes ``int(child.generate_state(1)[0])`` as that
group's ``nested_tune(seed=...)`` master seed, which derives per-fold seeds as
in gap 2. Groups run in parallel (``n_jobs``) while outer and inner levels run
sequentially inside a group, so results do not depend on ``n_jobs``.

R reference: tidymodels/nestedtune has no per-series tuning. The result shape
follows ``collect_metrics.nested_results_set()`` (``R/nested-results-set.R``),
which stacks one record per unit with a leading id column.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Hashable, List, Literal, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from py_rsample.nested import NestedResamples, nested_resamples
from py_tune.bayes import control_bayes
from py_tune.genetic import control_genetic
from py_tune.nested import NestedTuneResults, _agreement_table, nested_tune
from py_tune.selection import SelectionRule
from py_tune.sim_anneal import control_sim_anneal

from .parallel_utils import parallel_map, validate_n_jobs

COMPUTE_WARN_THRESHOLD = 50_000

_EMPTY_MESSAGE = "no group was tuned; every group is in .skipped (see the reasons there)."


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def _stack(frames: List[Tuple[Any, pd.DataFrame]], column: str) -> pd.DataFrame:
    parts = []
    for key, frame in frames:
        frame = frame.copy()
        frame.insert(0, column, key)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


@dataclass(frozen=True)
class NestedTuneGroupResults:
    """One :class:`py_tune.NestedTuneResults` per tuned group.

    Attributes:
        by_group: ``{group: NestedTuneResults}`` in sorted group order.
        skipped: ``{group: reason}`` for groups that were not tuned (too few
            rows, a design that could not be built or is too small, or, with
            ``on_group_error="record"``, a run that raised or whose every outer
            fold failed).

    The readers stack each group's reader output under a leading ``group``
    column. Each group's own reader warns when some of its outer folds failed.
    They raise ``ValueError`` when no group was tuned.
    """

    by_group: Mapping[Hashable, NestedTuneResults]
    skipped: Mapping[Hashable, str]

    @property
    def groups(self) -> List[Hashable]:
        return list(self.by_group)

    def _require_groups(self) -> None:
        if not self.by_group:
            raise ValueError(f"Cannot build this table: {_EMPTY_MESSAGE}")

    def collect_metrics(self, summarize: bool = True) -> pd.DataFrame:
        """Outer metrics per group: a leading ``group`` column, then each
        group's :meth:`NestedTuneResults.collect_metrics` rows (one per metric
        when ``summarize=True``, one per outer fold and metric otherwise)."""
        self._require_groups()
        return _stack(
            [(g, r.collect_metrics(summarize=summarize)) for g, r in self.by_group.items()],
            "group",
        )

    def collect_selections(self) -> pd.DataFrame:
        """Selected parameters per group and completed outer fold."""
        self._require_groups()
        return _stack([(g, r.collect_selections()) for g, r in self.by_group.items()], "group")

    def collect_notes(self) -> pd.DataFrame:
        """Notes of every outer fold of every tuned group (failed folds included)."""
        self._require_groups()
        return _stack([(g, r.collect_notes()) for g, r in self.by_group.items()], "group")

    def agreement(self, by_group: bool = True) -> pd.DataFrame:
        """How often outer folds chose the same parameter combination.

        Args:
            by_group: ``True`` tabulates within each group (leading ``group``
                column, ``prop`` relative to that group's completed folds).
                ``False`` pools the completed folds of all groups into one
                table, whose ``n`` sums to the total number of completed folds.
        """
        self._require_groups()
        if by_group:
            return _stack([(g, r.agreement()) for g, r in self.by_group.items()], "group")
        selections = []
        for r in self.by_group.values():
            selections.extend(f.selected for f in r._completed_folds("table"))
        return _agreement_table(selections)


@dataclass(frozen=True)
class WorkflowSetNestedTuneResults:
    """Per-group nested tuning results for every workflow of a ``WorkflowSet``.

    Attributes:
        by_workflow: ``{wflow_id: NestedTuneGroupResults}`` in set order.

    Readers prepend a ``wflow_id`` column to the per-group readers. Workflows
    with no tuned group are left out of the tables (they still appear in
    :attr:`skipped`); if no workflow tuned any group the readers raise.
    """

    by_workflow: Mapping[str, NestedTuneGroupResults]

    @property
    def skipped(self) -> pd.DataFrame:
        """``wflow_id``, ``group``, ``reason`` for every skipped (workflow, group)."""
        rows = [
            {"wflow_id": wid, "group": g, "reason": reason}
            for wid, res in self.by_workflow.items()
            for g, reason in res.skipped.items()
        ]
        return pd.DataFrame(rows, columns=["wflow_id", "group", "reason"])

    def _tuned(self) -> List[Tuple[str, NestedTuneGroupResults]]:
        tuned = [(wid, r) for wid, r in self.by_workflow.items() if r.by_group]
        if not tuned:
            raise ValueError(
                f"Cannot build this table: no workflow tuned any group; {_EMPTY_MESSAGE}"
            )
        return tuned

    def collect_metrics(self, summarize: bool = True) -> pd.DataFrame:
        return _stack(
            [(wid, r.collect_metrics(summarize=summarize)) for wid, r in self._tuned()], "wflow_id"
        )

    def collect_selections(self) -> pd.DataFrame:
        return _stack([(wid, r.collect_selections()) for wid, r in self._tuned()], "wflow_id")

    def collect_notes(self) -> pd.DataFrame:
        return _stack([(wid, r.collect_notes()) for wid, r in self._tuned()], "wflow_id")

    def agreement(self, by_group: bool = True) -> pd.DataFrame:
        return _stack(
            [(wid, r.agreement(by_group=by_group)) for wid, r in self._tuned()], "wflow_id"
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def nested_tune_per_group(
    workflow,
    data: pd.DataFrame,
    group_col: str,
    *,
    outside: Callable,
    outside_args: Optional[dict] = None,
    inside: Callable,
    inside_args: Optional[dict] = None,
    tuner: str = "grid",
    tuner_args: Optional[dict] = None,
    metrics=None,
    select: Optional[SelectionRule] = None,
    seed: Optional[int] = None,
    per_group_prep: bool = True,
    min_group_size: int = 30,
    n_jobs: Optional[int] = None,
    on_group_error: Literal["record", "raise"] = "record",
    date_column: Optional[str] = None,
    compute_warn_threshold: int = COMPUTE_WARN_THRESHOLD,
) -> NestedTuneGroupResults:
    """Nested-tune one workflow separately on every series of a stacked panel.

    Args:
        workflow: Unfitted workflow with at least one ``tune()`` placeholder.
        data: Stacked panel with one row per (group, time) observation.
        group_col: Column that identifies the series.
        outside, outside_args: Outer rset constructor, called as
            ``outside(group_rows, **outside_args)`` (see
            :func:`py_rsample.nested_resamples`).
        inside, inside_args: Inner rset constructor, called on each outer
            analysis set.
        tuner, tuner_args, metrics, select: Passed to
            :func:`py_tune.nested_tune` for every group.
        seed: Master seed; one child per group in sorted group order (see the
            module docstring).
        per_group_prep: Must be ``True``. Recipes are prepped on each inner
            analysis set of one group, so no step ever sees another group.
            ``False`` would require prepping on the pooled panel, which leaks
            other series (and this series' outer assessment rows) into
            preprocessing; it is refused rather than silently honoured.
        min_group_size: Groups with fewer rows are skipped.
        n_jobs: Parallelism over groups (loky). Outer and inner levels run
            sequentially inside a group. The large-group worker cap
            (``cap_workers_for_large_groups``) applies.
        on_group_error: ``"record"`` lists a group whose ``nested_tune`` call
            raised in ``skipped`` (and records fold-level failures in the
            group's folds); ``"raise"`` propagates the first error.
        date_column: Forwarded to :func:`py_rsample.nested_resamples` for its
            time-ordering check.
        compute_warn_threshold: Warn when ``groups x outer x inner x
            candidates`` (inner fits, counted before any fit runs) exceeds it.

    Returns:
        :class:`NestedTuneGroupResults`.

    Warns:
        UserWarning: once listing skipped groups, and once when the planned
            inner fit count exceeds ``compute_warn_threshold``.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"data must be a DataFrame, got {type(data).__name__}")
    if group_col not in data.columns:
        raise ValueError(f"group_col {group_col!r} is not a column of data")
    if on_group_error not in ("record", "raise"):
        raise ValueError(f"on_group_error must be 'record' or 'raise', got {on_group_error!r}")
    if not per_group_prep:
        raise ValueError(
            "per_group_prep=False is not supported: it would prep the recipe on the pooled "
            "panel, so other groups' rows (and this group's outer assessment rows) would "
            "enter preprocessing. Each group is tuned on its own rows only."
        )
    if isinstance(min_group_size, bool) or not isinstance(min_group_size, (int, np.integer)):
        raise ValueError(f"min_group_size must be an int, got {min_group_size!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise ValueError(f"seed must be an int or None, got {seed!r}")

    groups = _sorted_groups(data[group_col].dropna().unique())
    seeds = _group_seeds(seed, groups)
    skipped: Dict[Hashable, str] = {}
    designs: Dict[Hashable, NestedResamples] = {}
    for g in groups:
        rows = data[data[group_col] == g]
        if len(rows) < min_group_size:
            skipped[g] = f"{len(rows)} rows < min_group_size={min_group_size}"
            continue
        try:
            nr = nested_resamples(
                rows,
                outside,
                inside=inside,
                outside_args=outside_args,
                inside_args=inside_args,
                date_column=date_column,
            )
        except Exception as exc:
            skipped[g] = f"design could not be built: {type(exc).__name__}: {exc}"
            continue
        reason = _design_too_small(nr)
        if reason:
            skipped[g] = reason
            continue
        designs[g] = nr

    if skipped:
        listed = "; ".join(f"{g!r}: {r}" for g, r in skipped.items())
        warnings.warn(
            f"nested_tune_per_group skipped {len(skipped)} of {len(groups)} groups ({listed}). "
            "There is no pooled fallback: other groups' rows never enter a group's tuning. "
            "Lower min_group_size or shrink the design to tune them.",
            UserWarning,
            stacklevel=2,
        )

    candidates = _candidate_count(tuner, tuner_args or {})
    planned = sum(sum(len(inner) for inner in nr.inner) for nr in designs.values()) * candidates
    if planned > compute_warn_threshold:
        warnings.warn(
            f"nested_tune_per_group plans up to {planned} inner fits ({len(designs)} groups x "
            f"outer x inner x {candidates} candidates), above compute_warn_threshold="
            f"{compute_warn_threshold}. Consider fewer candidates, fewer splits, or tuning "
            "once on the pooled panel with a group-aware outer design.",
            UserWarning,
            stacklevel=2,
        )

    payloads = [
        (g, workflow, designs[g], tuner, tuner_args, metrics, select, seeds[g], on_group_error)
        for g in designs
    ]
    n_workers = validate_n_jobs(n_jobs, task_count=len(payloads), group_count=len(payloads))
    outcomes = parallel_map(
        _tune_one_group,
        payloads,
        n_jobs=n_workers,
        desc="groups",
        return_exceptions=False,
    )

    by_group: Dict[Hashable, NestedTuneResults] = {}
    all_failed: List[Hashable] = []
    for g, result, error in outcomes:
        if error is not None:
            skipped[g] = error
        elif not any(result.completed):
            # Every outer fold failed (recorded per fold). Keeping the group in
            # by_group would make every panel reader raise for all groups.
            notes = result.collect_notes()
            first = notes["message"].iloc[0] if len(notes) else "no notes recorded"
            skipped[g] = f"every outer fold failed; first error: {first}"
            all_failed.append(g)
        else:
            by_group[g] = result
    if all_failed:
        warnings.warn(
            f"nested_tune_per_group: every outer fold failed for {len(all_failed)} group(s) "
            f"({', '.join(repr(g) for g in all_failed)}); they are listed in .skipped with "
            "the first error and left out of the result tables.",
            UserWarning,
            stacklevel=2,
        )
    order = {g: i for i, g in enumerate(groups)}
    return NestedTuneGroupResults(
        by_group={g: by_group[g] for g in sorted(by_group, key=order.__getitem__)},
        skipped={g: skipped[g] for g in sorted(skipped, key=order.__getitem__)},
    )


def nested_tune_per_group_set(
    workflows: Mapping[str, Any],
    data: pd.DataFrame,
    group_col: str,
    *,
    tuner_args: Optional[dict] = None,
    **kwargs,
) -> WorkflowSetNestedTuneResults:
    """Run :func:`nested_tune_per_group` for every workflow (in order).

    ``tuner_args`` is either shared, or a dict keyed by ``wflow_id`` (any key
    overlap with the workflow ids makes it per-workflow; a workflow missing
    from it gets ``{}``). Every other keyword is shared, including ``seed``,
    so each workflow sees the same per-group seeds as a single call would.
    """
    ids = list(workflows)
    if isinstance(tuner_args, dict) and set(tuner_args) & set(ids):
        per_wf = {wid: tuner_args.get(wid, {}) for wid in ids}
    else:
        per_wf = {wid: tuner_args for wid in ids}
    return WorkflowSetNestedTuneResults(
        by_workflow={
            wid: nested_tune_per_group(
                workflows[wid], data, group_col, tuner_args=per_wf[wid], **kwargs
            )
            for wid in ids
        }
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _sorted_groups(values) -> List[Hashable]:
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def _group_seeds(seed: Optional[int], groups: List[Hashable]) -> Dict[Hashable, Optional[int]]:
    if seed is None:
        return {g: None for g in groups}
    children = np.random.SeedSequence(int(seed)).spawn(len(groups))
    return {g: int(c.generate_state(1)[0]) for g, c in zip(groups, children)}


def _design_too_small(nr: NestedResamples) -> Optional[str]:
    if len(nr) < 2:
        return f"design has {len(nr)} outer split(s); need at least 2"
    short = [
        f"{oid} ({len(inner)})" for oid, inner in zip(nr.outer_ids, nr.inner) if len(inner) < 2
    ]
    if short:
        return f"design has outer folds with fewer than 2 inner splits: {', '.join(short)}"
    return None


def _candidate_count(tuner: str, tuner_args: dict) -> int:
    """Upper bound on candidates evaluated per inner rset, for the compute guard."""
    if tuner in ("grid", "race_anova", "race_win_loss"):
        grid = tuner_args.get("grid")
        if isinstance(grid, pd.DataFrame):
            return max(len(grid), 1)
        levels = grid if isinstance(grid, (int, np.integer)) else 3
        n_params = len(tuner_args.get("param_info") or {}) or 1
        return int(levels) ** n_params
    if tuner == "random":
        size = tuner_args.get("size", tuner_args.get("n"))
        return int(size) if size is not None else 20
    if tuner == "bayes":
        c = tuner_args.get("control") or control_bayes()
        return int(c.n_initial) + int(c.n_iter)
    if tuner == "sim_anneal":
        c = tuner_args.get("control") or control_sim_anneal()
        return int(c.max_iter) + 1
    if tuner == "genetic":
        c = tuner_args.get("control") or control_genetic()
        return int(c.population_size) * int(c.n_generations)
    return 1


def _tune_one_group(payload):
    group, workflow, design, tuner, tuner_args, metrics, select, seed, on_group_error = payload
    try:
        result = nested_tune(
            workflow,
            design,
            tuner=tuner,
            tuner_args=tuner_args,
            metrics=metrics,
            select=select,
            seed=seed,
            n_jobs=1,
            inner_n_jobs=1,
            on_fold_error=on_group_error,
        )
    except Exception as exc:
        if on_group_error == "raise":
            raise
        return group, None, f"nested_tune failed: {type(exc).__name__}: {exc}"
    return group, result, None


__all__ = [
    "COMPUTE_WARN_THRESHOLD",
    "NestedTuneGroupResults",
    "WorkflowSetNestedTuneResults",
    "nested_tune_per_group",
]
