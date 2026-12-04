"""
Selection rules: how one candidate is picked from a ``TuneResults``.

``SelectionRule`` is a small frozen value object. The nested tuner
(:mod:`py_tune.nested`) applies it to every inner tuning run, and it is
serialisable with :func:`dataclasses.asdict` so a later refit can replay it.

R reference: tidymodels/nestedtune ``selection_rule()`` (``R/selection-rule.R``),
tune::select_by_pct_loss() and desirability2::select_best_desirability().
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .tune import _INFER, TuneResults

_RULES = ("best", "one_std_err", "pct_loss", "desirability")
_ORDERED_RULES = ("one_std_err", "pct_loss")
_GOALS = ("minimize", "maximize")
_DEFAULT_PCT_LOSS_LIMIT = 2


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool)


@dataclass(frozen=True)
class DesirabilityGoal:
    """One goal of the ``"desirability"`` rule (desirability2's ``minimize``/``maximize``).

    Attributes:
        name: A metric name, or a tuned parameter column of the grid.
        goal: ``"minimize"`` or ``"maximize"``.
        low, high: The ramp's bounds. A value at or past the good end scores
            1, at or past the bad end 0, and linearly in between. A bound
            left as ``None`` is set from the tuning run being scored (the
            smallest / largest candidate value), as desirability2 does.
        scale: Exponent applied to the ramp (desirability2's ``scale``);
            above 1 makes the goal harder to satisfy, below 1 easier.
    """

    name: str
    goal: Literal["minimize", "maximize"] = "minimize"
    low: Optional[float] = None
    high: Optional[float] = None
    scale: float = 1.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"goals: each goal needs a non-empty name, got {self.name!r}")
        if self.goal not in _GOALS:
            raise ValueError(
                f"goals: goal for {self.name!r} must be one of {list(_GOALS)}, got {self.goal!r}"
            )
        for bound in ("low", "high"):
            v = getattr(self, bound)
            if v is not None and (not _is_number(v) or not math.isfinite(v)):
                raise ValueError(
                    f"goals: {bound} for {self.name!r} must be a finite number or None"
                )
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError(
                f"goals: low ({self.low}) must not exceed high ({self.high}) for {self.name!r}"
            )
        if not _is_number(self.scale) or not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError(f"goals: scale for {self.name!r} must be a positive number")
        object.__setattr__(self, "scale", float(self.scale))

    def score(self, values: np.ndarray) -> np.ndarray:
        """Individual desirability of ``values`` (bounds filled from ``values``)."""
        x = np.asarray(values, dtype=float)
        low = float(np.nanmin(x)) if self.low is None else float(self.low)
        high = float(np.nanmax(x)) if self.high is None else float(self.high)
        if high == low:
            if self.low is None or self.high is None:
                # Every candidate shares the value the missing bound was taken
                # from: the goal cannot tell them apart.
                d = np.ones_like(x)
            elif self.goal == "maximize":
                d = (x >= high).astype(float)
            else:
                d = (x <= low).astype(float)
        elif self.goal == "maximize":
            d = (x - low) / (high - low)
        else:
            d = (high - x) / (high - low)
        d = np.clip(d, 0.0, 1.0) ** self.scale
        return np.where(np.isnan(x), 0.0, d)


GoalsInput = Union[
    Mapping[str, Union[str, Mapping[str, Any]]],
    Sequence[Union[DesirabilityGoal, Mapping[str, Any]]],
]


def _normalize_goals(goals: GoalsInput) -> Tuple[DesirabilityGoal, ...]:
    """Turn the accepted goal spellings into a tuple of ``DesirabilityGoal``."""
    out = []
    if isinstance(goals, Mapping):
        for name, spec in goals.items():
            if isinstance(spec, str):
                out.append(DesirabilityGoal(name, spec))
            elif isinstance(spec, Mapping):
                extra = set(spec) - {"goal", "low", "high", "scale"}
                if extra:
                    raise ValueError(f"goals: unknown keys {sorted(extra)} for {name!r}")
                out.append(DesirabilityGoal(name, **dict(spec)))
            else:
                raise ValueError(
                    f"goals: {name!r} must map to 'minimize'/'maximize' or a dict, "
                    f"got {type(spec).__name__}"
                )
    elif isinstance(goals, (list, tuple)):
        for g in goals:
            if isinstance(g, DesirabilityGoal):
                out.append(g)
            elif isinstance(g, Mapping):
                out.append(DesirabilityGoal(**dict(g)))
            else:
                raise ValueError(
                    f"goals: each entry must be a DesirabilityGoal or dict, got {type(g).__name__}"
                )
    else:
        raise ValueError(
            "goals must be a dict {name: 'minimize'|'maximize'|{...}} or a sequence of "
            f"DesirabilityGoal, got {type(goals).__name__}"
        )
    if not out:
        raise ValueError("goals: rule='desirability' needs at least one goal")
    names = [g.name for g in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"goals: duplicate goal names {dupes}")
    return tuple(out)


def _candidate_table(results: TuneResults, names: Sequence[str]) -> pd.DataFrame:
    """One row per candidate: the grid joined to the mean of each metric in ``names``."""
    metrics = getattr(results, "metrics", None)
    grid = getattr(results, "grid", None)
    if metrics is None or metrics.empty:
        raise ValueError("desirability: tuning results have no metrics to score")
    grid = grid if grid is not None and not grid.empty else metrics[[".config"]].drop_duplicates()
    params = [c for c in grid.columns if c != ".config"]
    if "metric" in metrics.columns:
        available = list(dict.fromkeys(metrics["metric"].astype(str)))
        wanted = [n for n in names if n not in params]
        missing = [n for n in wanted if n not in available]
        if missing:
            raise ValueError(
                f"desirability: goal name(s) {missing} are neither a metric "
                f"({available}) nor a tuned parameter ({params})"
            )
        sub = metrics[metrics["metric"].isin(wanted)]
        wide = (
            sub.groupby([".config", "metric"])["value"].mean().unstack("metric").reset_index()
            if wanted
            else metrics[[".config"]].drop_duplicates()
        )
    else:
        available = [c for c in metrics.columns if c != ".config" and c not in params]
        wanted = [n for n in names if n not in params]
        missing = [n for n in wanted if n not in metrics.columns]
        if missing:
            raise ValueError(
                f"desirability: goal name(s) {missing} are neither a metric "
                f"({available}) nor a tuned parameter ({params})"
            )
        wide = metrics.groupby(".config")[wanted].mean().reset_index()
    wide.columns.name = None
    # Keep the grid's candidate order so ties resolve to the first candidate.
    table = grid.merge(wide, on=".config", how="inner")
    if table.empty:
        raise ValueError("desirability: no candidate has metrics to score")
    return table


def select_by_desirability(
    results: TuneResults, goals: GoalsInput, details: bool = False
) -> Union[Dict[str, Any], pd.DataFrame]:
    """Pick the candidate with the highest overall desirability.

    Mirrors ``desirability2::select_best_desirability()``: each goal maps a
    metric's per-candidate mean (or a tuned parameter's value) onto ``[0, 1]``
    with a ``minimize``/``maximize`` ramp between ``low`` and ``high`` raised
    to ``scale``; the overall desirability is the geometric mean of the
    goals, so one goal at 0 makes the candidate 0. The highest overall wins,
    ties going to the first candidate in grid order.

    Args:
        results: A ``TuneResults``.
        goals: ``{name: "minimize" | "maximize" | {"goal", "low", "high", "scale"}}``
            or a sequence of :class:`DesirabilityGoal` (or their dicts).
        details: ``True`` returns the scored table (``.d_<name>`` per goal and
            ``.d_overall``), sorted best first, instead of the parameters.

    Returns:
        The chosen parameters as a dict, or the scored table.
    """
    goal_objs = (
        goals
        if isinstance(goals, tuple) and all(isinstance(g, DesirabilityGoal) for g in goals)
        else _normalize_goals(goals)
    )
    table = _candidate_table(results, [g.name for g in goal_objs])
    grid = getattr(results, "grid", None)
    params = [c for c in (grid.columns if grid is not None else []) if c != ".config"]
    d_cols = []
    for g in goal_objs:
        col = f".d_{g.name}"
        table[col] = g.score(table[g.name].to_numpy(dtype=float))
        d_cols.append(col)
    d = table[d_cols].to_numpy(dtype=float)
    table[".d_overall"] = np.prod(d, axis=1) ** (1.0 / len(d_cols))
    table = table.sort_values(".d_overall", ascending=False, kind="mergesort").reset_index(
        drop=True
    )
    if details:
        return table
    return table[params].iloc[0].to_dict()


@dataclass(frozen=True)
class SelectionRule:
    """How to pick one parameter combination from a tuning run.

    Attributes:
        rule: ``"best"`` (:meth:`TuneResults.select_best`), ``"one_std_err"``
            (:meth:`TuneResults.select_by_one_std_err`), ``"pct_loss"``
            (:meth:`TuneResults.select_by_pct_loss`, as
            ``tune::select_by_pct_loss``) or ``"desirability"``
            (:func:`select_by_desirability`, as
            ``desirability2::select_best_desirability``).
        metric: Metric to rank by. ``None`` means the first metric of the
            metric set the tuner was given (or, with no metric set, the first
            metric in the tuning results). ``"desirability"`` ignores it and
            scores on its goals alone.
        maximize: ``None`` infers the direction from the metric name, as
            ``select_best`` does. ``True``/``False`` overrides it.
        order_by: ``one_std_err`` / ``pct_loss``. Parameter columns that define
            "simpler"; the first acceptable candidate in this order is chosen.
            Required by ``pct_loss`` (as R requires an ordering).
        descending: ``one_std_err`` / ``pct_loss``. One flag per ``order_by``
            column; ``True`` means larger values are simpler (for example
            ``penalty``).
        limit: ``pct_loss`` only. Acceptable loss against the best, in
            percent; ``None`` takes tune's default of 2.
        goals: ``desirability`` only. ``{name: "minimize" | "maximize" |
            {"goal", "low", "high", "scale"}}`` or a sequence of
            :class:`DesirabilityGoal`; stored as a tuple of
            ``DesirabilityGoal``. Names are metrics or tuned parameters.
    """

    rule: Literal["best", "one_std_err", "pct_loss", "desirability"] = "best"
    metric: Optional[str] = None
    maximize: Optional[bool] = None
    order_by: Optional[Sequence[str]] = None
    descending: Optional[Sequence[bool]] = None
    limit: Optional[float] = None
    goals: Optional[Any] = None

    def __post_init__(self):
        if self.rule not in _RULES:
            raise ValueError(f"rule must be one of {list(_RULES)}, got {self.rule!r}")
        if self.metric is not None and not isinstance(self.metric, str):
            raise ValueError(f"metric must be a string or None, got {type(self.metric).__name__}")
        if self.maximize is not None and not isinstance(self.maximize, bool):
            raise ValueError("maximize must be True, False or None")
        if self.rule != "pct_loss" and self.limit is not None:
            raise ValueError(f"limit belongs to rule='pct_loss' alone, not rule={self.rule!r}")
        if self.rule != "desirability" and self.goals is not None:
            raise ValueError(f"goals belong to rule='desirability' alone, not rule={self.rule!r}")
        if self.rule in ("best", "desirability"):
            if self.order_by is not None:
                raise ValueError("order_by is only used by rule='one_std_err' or 'pct_loss'")
            if self.descending is not None:
                raise ValueError("descending is only used by rule='one_std_err' or 'pct_loss'")
            if self.rule == "desirability":
                if self.goals is None:
                    raise ValueError("rule='desirability' needs goals")
                object.__setattr__(self, "goals", _normalize_goals(self.goals))
            return
        if isinstance(self.order_by, str):
            raise ValueError("order_by must be a sequence of column names, not a string")
        if self.order_by is not None and len(self.order_by) == 0:
            raise ValueError("order_by must name at least one parameter column")
        if self.rule == "pct_loss":
            if self.order_by is None:
                raise ValueError(
                    "rule='pct_loss' needs order_by: the parameter columns that order the "
                    "candidates from simplest to most complex"
                )
            if self.limit is not None and (
                not _is_number(self.limit) or not math.isfinite(self.limit) or self.limit < 0
            ):
                raise ValueError(
                    f"limit must be a single non-negative number (percent), got {self.limit!r}"
                )
        if self.descending is not None:
            if isinstance(self.descending, bool):
                raise ValueError("descending must be a sequence of booleans, one per order_by")
            if self.order_by is None:
                raise ValueError("descending needs order_by")
            if len(self.descending) != len(self.order_by):
                raise ValueError(
                    f"descending has {len(self.descending)} entries but order_by has "
                    f"{len(self.order_by)}"
                )

    def with_metric(self, metric: str) -> "SelectionRule":
        """Copy of this rule with ``metric`` filled in."""
        return SelectionRule(
            rule=self.rule,
            metric=metric,
            maximize=self.maximize,
            order_by=self.order_by,
            descending=self.descending,
            limit=self.limit,
            goals=self.goals,
        )

    def select(self, results: TuneResults, default_metric: Optional[str] = None) -> Dict[str, Any]:
        """Apply the rule to ``results`` and return the chosen parameters.

        Args:
            results: A ``TuneResults`` from any of the seven tuners.
            default_metric: Used when ``metric`` is ``None``. When both are
                ``None``, the first metric in ``results.metrics`` is used.
        """
        if self.rule == "desirability":
            return select_by_desirability(results, self.goals)
        metric = self.metric or default_metric
        if metric is None:
            metrics = getattr(results, "metrics", None)
            if metrics is None or metrics.empty or "metric" not in metrics.columns:
                raise ValueError("SelectionRule: tuning results have no metrics to select on")
            metric = str(metrics["metric"].iloc[0])
        maximize = _INFER if self.maximize is None else self.maximize
        if self.rule == "best":
            return results.select_best(metric, maximize=maximize)
        order_by = list(self.order_by) if self.order_by is not None else None
        desc = list(self.descending) if self.descending is not None else False
        if self.rule == "pct_loss":
            limit = _DEFAULT_PCT_LOSS_LIMIT if self.limit is None else self.limit
            return results.select_by_pct_loss(
                metric, maximize=maximize, order_by=order_by, desc=desc, limit=limit
            )
        return results.select_by_one_std_err(
            metric, maximize=maximize, order_by=order_by, desc=desc
        )


__all__ = ["SelectionRule", "DesirabilityGoal", "select_by_desirability"]
