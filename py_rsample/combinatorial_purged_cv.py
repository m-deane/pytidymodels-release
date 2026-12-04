"""
Combinatorial purged cross-validation (López de Prado, AFML ch. 12).

``purged_cv`` is blocked K-fold: ``v`` contiguous test blocks, one per fold.
This module is the combinatorial counterpart. The sorted unique dates are cut
into ``N`` contiguous groups and every ``C(N, k)`` choice of ``k`` groups is a
test set. Training dates whose label window overlaps a test span are purged,
and ``embargo`` trading dates after every test span are dropped.
``cpcv_path_map`` stitches those out-of-sample blocks into
``phi = k * C(N, k) / N`` complete backtest paths.

Date grouping, the purge window and the embargo window match ``cpcv_splits`` /
``cpcv_path_map`` in qs-omega ``main/strategy_lab/validation.py`` (commit
7350089). ``horizon`` and ``embargo`` are positions on the sorted unique-date
calendar, so every row of a date moves together on a symbol×date panel.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)
from py_rsample.split import RSplit, Split


@dataclass(frozen=True)
class CPCVSplit:
    """One combinatorial split: ``k`` test groups plus purged training dates."""

    index: int
    test_groups: tuple[int, ...]
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def n_cpcv_paths(n_groups: int, k_test: int) -> int:
    """Number of complete backtest paths, ``phi = k * C(N, k) / N = C(N - 1, k - 1)``."""
    _require_int(n_groups, "n_groups", 2)
    _require_int(k_test, "k_test", 1)
    if k_test >= n_groups:
        raise ValueError(f"k_test must be in [1, n_groups) (got k={k_test}, N={n_groups})")
    return comb(n_groups - 1, k_test - 1)


def cpcv_groups(
    dates: Union[pd.DatetimeIndex, pd.Series, np.ndarray], n_groups: int
) -> List[pd.DatetimeIndex]:
    """Split sorted unique ``dates`` into ``n_groups`` contiguous, near-equal blocks."""
    dates = _as_unique_dates(dates)
    _require_int(n_groups, "n_groups", 2)
    if len(dates) < n_groups:
        raise ValueError(
            f"need >= 2 groups and >= n_groups dates (got N={n_groups}, {len(dates)} dates)"
        )
    return [dates[idx] for idx in np.array_split(np.arange(len(dates)), n_groups)]


def cpcv_splits(
    dates: Union[pd.DatetimeIndex, pd.Series, np.ndarray],
    n_groups: int,
    k_test: int,
    horizon: int,
    embargo: int,
) -> List[CPCVSplit]:
    """All ``C(N, k)`` purged and embargoed splits over a trading calendar.

    ``horizon`` and ``embargo`` are trading dates (positions in the sorted
    unique ``dates``). For a test group spanning positions ``[s, e]`` the
    training set excludes ``[s - horizon, e + embargo]``: ``[s - horizon, s)``
    is the purge (labels ``[t, t + horizon]`` reach into the test span) and
    ``(e, e + embargo]`` is the embargo.
    """
    _require_int(n_groups, "n_groups", 2)
    _require_int(k_test, "k_test", 1)
    horizon_n = _require_int(horizon, "horizon", 0)
    embargo_n = _require_int(embargo, "embargo", 0)
    if k_test >= n_groups:
        raise ValueError(f"k_test must be in [1, n_groups) (got k={k_test}, N={n_groups})")
    dates = _as_unique_dates(dates)
    groups = cpcv_groups(dates, n_groups)
    pos = {
        g: (int(dates.get_loc(grp[0])), int(dates.get_loc(grp[-1]))) for g, grp in enumerate(groups)
    }
    n = len(dates)
    splits: List[CPCVSplit] = []
    for i, test in enumerate(combinations(range(n_groups), k_test)):
        blocked = np.zeros(n, dtype=bool)
        for g in test:
            s, e = pos[g]
            blocked[max(0, s - horizon_n) : min(n, e + embargo_n + 1)] = True
        test_dates = pd.DatetimeIndex(np.concatenate([groups[g].values for g in test]))
        splits.append(
            CPCVSplit(
                index=i,
                test_groups=tuple(test),
                train_dates=dates[~blocked],
                test_dates=test_dates,
            )
        )
    return splits


def cpcv_path_map(n_groups: int, k_test: int) -> List[dict[int, int]]:
    """Assign each test group on each split to one backtest path.

    Returns ``phi`` dicts, one per path. Path ``p`` maps group ``g`` to the
    index of the split (in :func:`cpcv_splits` order) whose test block fills
    group ``g`` on that path. Each group is tested in exactly ``phi`` splits;
    path ``p`` takes the ``p``-th of them, so every split's test groups are
    used once across all paths and every path covers every group once.
    """
    _require_int(n_groups, "n_groups", 2)
    _require_int(k_test, "k_test", 1)
    if k_test >= n_groups:
        raise ValueError(f"k_test must be in [1, n_groups) (got k={k_test}, N={n_groups})")
    splits = list(combinations(range(n_groups), k_test))
    by_group: dict[int, List[int]] = {g: [] for g in range(n_groups)}
    for i, test in enumerate(splits):
        for g in test:
            by_group[g].append(i)
    phi = n_cpcv_paths(n_groups, k_test)
    return [{g: by_group[g][p] for g in range(n_groups)} for p in range(phi)]


class CombinatorialPurgedCV:
    """Iterable of purged combinatorial ``RSplit`` folds, plus the path map."""

    def __init__(
        self,
        splits: List[RSplit],
        n_groups: int,
        k_test: int,
        horizon: int,
        embargo: int,
        test_groups: List[tuple[int, ...]],
        path_map: List[dict[int, int]],
    ):
        self.splits = splits
        self.n_groups = n_groups
        self.k_test = k_test
        self.horizon = horizon
        self.embargo = embargo
        self.test_groups = test_groups
        self.path_map = path_map

    def __iter__(self):
        return iter(self.splits)

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, idx):
        return self.splits[idx]

    def __repr__(self):
        return (
            f"CombinatorialPurgedCV(n_groups={self.n_groups}, k_test={self.k_test}, "
            f"splits={len(self.splits)}, paths={len(self.path_map)}, "
            f"horizon={self.horizon}, embargo={self.embargo})"
        )


def combinatorial_purged_cv(
    data: pd.DataFrame,
    date_column: str,
    n_groups: int = 6,
    k_test: int = 2,
    horizon: int = 0,
    embargo: int = 0,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> CombinatorialPurgedCV:
    """Purged combinatorial splits over the unique dates in ``data``.

    Every row sharing a date is kept together: a date is entirely in training,
    entirely in the test groups, or entirely in the purge/embargo gap. On a
    single series this is the same partition :func:`cpcv_splits` returns.

    ``horizon`` is the purge width and ``embargo`` the embargo width, both in
    unique dates. ``audit_resamples(cv, date_column=..., target_horizon=horizon)``
    reports no ``insufficient_gap`` when ``embargo >= horizon`` (the row gap is
    at least the number of purged or embargoed dates). ``horizon=0, embargo=0``
    is combinatorial blocked K-fold with no gap.

    Args:
        data: Frame sorted non-decreasing by ``date_column``. Duplicate dates
            (a symbol×date panel) are allowed.
        date_column: Datetime column.
        n_groups: Contiguous calendar groups ``N`` (``C(N, k)`` splits).
        k_test: Test groups per split, ``1 <= k_test < n_groups``.
        horizon: Unique dates purged immediately before each test group.
        embargo: Unique dates dropped immediately after each test group.
        target: Target column; NaN-target rows are dropped when ``drop_na_target``.
        drop_na_target: Drop NaN-target rows (default True).

    Returns:
        :class:`CombinatorialPurgedCV`. Fold ids are ``Fold01``... in the same
        order as :func:`cpcv_splits`. ``path_map`` is :func:`cpcv_path_map`.
    """
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=3)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=3)
    _require_sorted_dates(data, date_column)
    n_groups_n = _require_int(n_groups, "n_groups", 2)
    k_test_n = _require_int(k_test, "k_test", 1)
    horizon_n = _require_int(horizon, "horizon", 0)
    embargo_n = _require_int(embargo, "embargo", 0)

    calendar = cpcv_splits(data[date_column], n_groups_n, k_test_n, horizon_n, embargo_n)
    values = data[date_column]
    splits: List[RSplit] = []
    for spec in calendar:
        in_id = np.flatnonzero(values.isin(spec.train_dates).to_numpy())
        out_id = np.flatnonzero(values.isin(spec.test_dates).to_numpy())
        splits.append(
            RSplit(
                Split(
                    data=data,
                    in_id=in_id,
                    out_id=out_id,
                    id=f"Fold{spec.index + 1:02d}",
                )
            )
        )
    return CombinatorialPurgedCV(
        splits=splits,
        n_groups=n_groups_n,
        k_test=k_test_n,
        horizon=horizon_n,
        embargo=embargo_n,
        test_groups=[spec.test_groups for spec in calendar],
        path_map=cpcv_path_map(n_groups_n, k_test_n),
    )


def _require_int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return out


def _as_unique_dates(dates: Union[pd.DatetimeIndex, pd.Series, np.ndarray]) -> pd.DatetimeIndex:
    try:
        converted = pd.to_datetime(dates)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"dates must be datetime-like ({exc})") from exc
    values = converted if isinstance(converted, pd.DatetimeIndex) else pd.DatetimeIndex(converted)
    if bool(values.hasnans):
        raise ValueError("dates contain NaT")
    unique = pd.DatetimeIndex(sorted(pd.unique(values)))
    if len(unique) == 0:
        raise ValueError("dates is empty")
    return unique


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
