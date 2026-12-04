"""
Expanding walk-forward splits that score one cross-section per rebalance date.

``time_series_cv`` counts rows. On a symbol×date panel a row window can put
part of one date in training and the rest in assessment. ``VintageCV`` refuses
that shape when ``group_by`` is missing (the panel-collapse guard). This
splitter does not count rows: each assessment fold is every row on one
rebalance date, and each date is wholly in training, in the embargo gap, or in
that one cross-section.

The training window expands. ``retrain_every`` freezes the training cutoff for
that many consecutive rebalance dates, matching a model that is refit on a
cadence and then reused. An integer ``embargo`` holds out that many unique
dates immediately before the anchor rebalance, so
``audit_resamples(cv, date_column=..., target_horizon=embargo)`` reports no
``insufficient_gap``. A string or ``Timedelta`` embargo is a calendar offset
subtracted from the anchor date (``date <= anchor - embargo``), which is the
qs-omega ``_run_walk_forward`` rule. Weekly, monthly and quarterly rebalance
dates are the last observation in each period, matching ``_rebalance_dates``.
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)
from py_rsample.period_parser import _parse_period_string
from py_rsample.split import RSplit, Split

_PERIOD_FREQ = {"weekly": "W", "monthly": "M", "quarterly": "Q"}


class WalkForwardCV:
    """Expanding walk-forward folds, one assessment cross-section each."""

    def __init__(
        self,
        splits: List[RSplit],
        rebalance: Union[str, int],
        embargo: Union[int, str, pd.Timedelta],
        retrain_every: int,
        min_train: Union[int, str, pd.Timedelta],
        rebalance_dates: List[pd.Timestamp],
        anchors: List[pd.Timestamp],
        embargo_dates: Optional[int],
    ):
        self.splits = splits
        self.rebalance = rebalance
        self.embargo = embargo
        self.retrain_every = retrain_every
        self.min_train = min_train
        self.rebalance_dates = rebalance_dates
        self.anchors = anchors
        # Unique dates held out before the anchor when ``embargo`` is an int.
        # ``None`` when ``embargo`` is a calendar offset.
        self.embargo_dates = embargo_dates

    def __iter__(self):
        return iter(self.splits)

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, idx):
        return self.splits[idx]

    def __repr__(self):
        return (
            f"WalkForwardCV(expanding, {len(self.splits)} splits, "
            f"rebalance={self.rebalance!r}, embargo={self.embargo!r}, "
            f"retrain_every={self.retrain_every})"
        )


def walk_forward_cv(
    data: pd.DataFrame,
    date_column: str,
    rebalance: Union[str, int] = "monthly",
    embargo: Union[int, str, pd.Timedelta] = 0,
    retrain_every: int = 1,
    min_train: Union[int, str, pd.Timedelta] = 0,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> WalkForwardCV:
    """Expanding walk-forward: one full cross-section per rebalance date.

    Training rows are every observation on dates up to the anchor cutoff.
    Assessment rows are every observation on the rebalance date (one
    symbol×date cross-section, not a row window). Dates strictly between the
    cutoff and the rebalance date are in neither set.

    Args:
        data: Frame sorted non-decreasing by ``date_column``. Duplicate dates
            are the cross-section and stay together.
        date_column: Datetime column.
        rebalance: ``"weekly"``, ``"monthly"`` or ``"quarterly"`` (last
            observation in each period), or a positive int (every n-th unique
            date, 1-based: the 5th, 10th, ... date when ``rebalance=5``).
        embargo: Gap before the anchor rebalance. An int is that many unique
            dates (the audit horizon). A period string or ``Timedelta`` is
            subtracted from the anchor timestamp; Strategy Lab's calendar rule
            is ``Timedelta(days=int(horizon * 1.6) + 5)``.
        retrain_every: Refit cadence along the eligible rebalance dates. Fold
            ``i`` trains through the cutoff of date ``i - (i % retrain_every)``.
            ``1`` refits at every rebalance.
        min_train: When an int, the anchor's own expanding window (before the
            cadence freeze) must contain at least this many unique dates.
            ``0`` only requires a non-empty window. A period string or
            ``Timedelta`` keeps rebalance dates on or after the first date plus
            that span (Strategy Lab ``min_train_days``).
        target: Target column; NaN-target rows are dropped when ``drop_na_target``.
        drop_na_target: Drop NaN-target rows (default True).

    Returns:
        :class:`WalkForwardCV` of ``RSplit`` objects (ids ``Slice001``...).
        ``rebalance_dates[i]`` is the assessment date of fold ``i`` and
        ``anchors[i]`` is the rebalance date that set its training cutoff.
    """
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=3)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=3)
    _require_sorted_dates(data, date_column)
    retrain_n = _require_int(retrain_every, "retrain_every", 1)
    embargo_kind, embargo_value = _resolve_span(embargo, "embargo")
    min_kind, min_value = _resolve_span(min_train, "min_train")

    dates = pd.DatetimeIndex(pd.unique(data[date_column]))
    if dates.hasnans:
        raise ValueError(f"Column '{date_column}' contains NaT")
    rebals = _rebalance_calendar(dates, rebalance)
    position = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    first = pd.Timestamp(dates[0])

    eligible: List[pd.Timestamp] = []
    own_train: dict[pd.Timestamp, pd.DatetimeIndex] = {}
    for raw in rebals:
        t = pd.Timestamp(raw)
        if t not in position:
            raise ValueError(f"Rebalance date {t} is not in '{date_column}'")
        if min_kind == "calendar" and t < first + min_value:
            continue
        train_dates = _train_dates(dates, position, t, embargo_kind, embargo_value)
        if min_kind == "count":
            if len(train_dates) < max(int(min_value), 1):
                continue
        elif len(train_dates) < 1:
            continue
        eligible.append(t)
        own_train[t] = train_dates

    if not eligible:
        raise ValueError(
            "Not enough data to create any splits with "
            f"rebalance={rebalance!r}, embargo={embargo!r}, min_train={min_train!r} "
            f"({len(dates)} unique dates)."
        )

    values = data[date_column]
    splits: List[RSplit] = []
    anchors: List[pd.Timestamp] = []
    scored: List[pd.Timestamp] = []
    for i, t in enumerate(eligible):
        anchor = eligible[i - (i % retrain_n)]
        train_dates = own_train[anchor]
        in_id = np.flatnonzero(values.isin(train_dates).to_numpy())
        out_id = np.flatnonzero(values.isin([t]).to_numpy())
        if out_id.size == 0 or in_id.size == 0:
            raise RuntimeError(f"Rebalance date {t} produced an empty train or test set")
        splits.append(
            RSplit(
                Split(data=data, in_id=in_id, out_id=out_id, id=f"Slice{i + 1:03d}"),
                rsplit_class="walk_forward_split",
                split_args={"kind": "walk_forward_split"},
            )
        )
        anchors.append(anchor)
        scored.append(t)

    return WalkForwardCV(
        splits=splits,
        rebalance=rebalance,
        embargo=embargo,
        retrain_every=retrain_n,
        min_train=min_train,
        rebalance_dates=scored,
        anchors=anchors,
        embargo_dates=int(embargo_value) if embargo_kind == "count" else None,
    )


def _train_dates(
    dates: pd.DatetimeIndex,
    position: dict[pd.Timestamp, int],
    anchor: pd.Timestamp,
    kind: str,
    value: Union[int, pd.Timedelta],
) -> pd.DatetimeIndex:
    """Unique dates in the expanding window for ``anchor``.

    An integer embargo of ``E`` leaves dates ``[0, j - E - 1]`` where ``j`` is
    the anchor's position, so exactly ``E`` unique dates sit between the last
    training date and the anchor. A calendar embargo keeps ``date <= anchor - offset``
    and always drops the anchor date itself.
    """
    anchor = pd.Timestamp(anchor)
    if kind == "calendar":
        cutoff = anchor - value
        kept = dates[dates <= cutoff]
        return kept[kept < anchor]
    j = position[anchor]
    last = j - int(value) - 1
    if last < 0:
        return dates[:0]
    return dates[: last + 1]


def _rebalance_calendar(dates: pd.DatetimeIndex, rebalance: Union[str, int]) -> List[pd.Timestamp]:
    if isinstance(rebalance, bool):
        raise ValueError(
            "rebalance must be 'weekly', 'monthly', 'quarterly', or a positive integer, "
            f"got {rebalance!r}"
        )
    if isinstance(rebalance, (int, np.integer)):
        step = int(rebalance)
        if step < 1:
            raise ValueError(f"rebalance step must be >= 1, got {step}")
        return [pd.Timestamp(dates[i]) for i in range(step - 1, len(dates), step)]
    if not isinstance(rebalance, str) or rebalance not in _PERIOD_FREQ:
        raise ValueError(
            "rebalance must be 'weekly', 'monthly', 'quarterly', or a positive integer "
            f"(every n-th unique date), got {rebalance!r}"
        )
    # Same period-end rule as qs-omega engine._rebalance_dates (7350089):
    # the last observation in each week (Sunday-ending), month or quarter.
    series = pd.Series(dates, index=dates)
    last = series.groupby(series.index.to_period(_PERIOD_FREQ[rebalance])).max()
    return list(pd.DatetimeIndex(last.to_numpy()))


def _resolve_span(value: object, name: str) -> tuple[str, Union[int, pd.Timedelta]]:
    """Return ``("count", int)`` or ``("calendar", Timedelta)``."""
    if isinstance(value, bool):
        raise ValueError(
            f"{name} must be a non-negative int, period string, or Timedelta, got {value!r}"
        )
    if isinstance(value, (int, np.integer)):
        if int(value) < 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        return "count", int(value)
    if isinstance(value, str):
        return "calendar", _parse_period_string(value)
    if isinstance(value, pd.Timedelta):
        if value < pd.Timedelta(0):
            raise ValueError(f"{name} must be non-negative, got {value!r}")
        return "calendar", value
    raise ValueError(
        f"{name} must be a non-negative int, period string, or Timedelta, got {value!r}"
    )


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return out


def _require_sorted_dates(data: pd.DataFrame, date_column: str) -> None:
    if date_column not in data.columns:
        raise ValueError(
            f"Date column '{date_column}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )
    if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        raise ValueError(f"Column '{date_column}' must be datetime type")
    if len(data) == 0:
        raise ValueError("data is empty")
    vals = data[date_column].to_numpy()
    if len(vals) > 1 and not bool(np.all(vals[:-1] <= vals[1:])):
        raise ValueError(
            f"Date column '{date_column}' is not sorted in ascending order. "
            f"Sort first with: data = data.sort_values('{date_column}').reset_index(drop=True)"
        )
