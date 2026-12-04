"""
Purged and embargoed time-series cross-validation (Lopez de Prado).

K contiguous test folds in time order. For each fold the training set is every
other row except (a) a ``purge`` window immediately before the test block (labels
there overlap the test period) and (b) an ``embargo`` window immediately after it.
This is blocked K-fold, one test block per fold. Combinatorial purged CV
(every ``C(N, k)`` choice of test groups, plus the backtest path map) is
:func:`py_rsample.combinatorial_purged_cv`.
"""

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)
from py_rsample.period_parser import parse_period
from py_rsample.split import RSplit, Split


class PurgedCV:
    """Iterable container of purged/embargoed RSplit folds."""

    def __init__(self, splits: List[RSplit], v: int, purge: int, embargo: int):
        self.splits = splits
        self.v = v
        self.purge = purge
        self.embargo = embargo

    def __iter__(self):
        return iter(self.splits)

    def __len__(self):
        return len(self.splits)

    def __getitem__(self, idx):
        return self.splits[idx]

    def __repr__(self):
        return f"PurgedCV(v={self.v}, purge={self.purge}, embargo={self.embargo})"


def purged_cv(
    data: pd.DataFrame,
    date_column: Optional[str] = None,
    v: int = 5,
    purge: Union[int, str, pd.Timedelta] = 0,
    embargo: Union[int, str, pd.Timedelta] = 0,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> PurgedCV:
    """
    Create purged and embargoed blocked K-fold splits for time series.

    Args:
        data: DataFrame ordered chronologically.
        date_column: Datetime column (validated sorted). If None, row order is used.
        v: Number of contiguous test folds.
        purge: Rows (int) or period string/Timedelta dropped from training before each test block.
        embargo: Rows (int) or period string/Timedelta dropped from training after each test block.
        target: Target column; rows with NaN target dropped when ``drop_na_target``.
        drop_na_target: Drop NaN-target rows (default True).

    Returns:
        PurgedCV of RSplit objects (ids ``Fold01``...). ``purge=0, embargo=0``
        gives plain blocked K-fold.
    """
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=3)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=3)
    if date_column is not None:
        if date_column not in data.columns:
            raise ValueError(
                f"Date column '{date_column}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )
        if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
            raise ValueError(f"Column '{date_column}' must be datetime type")
        vals = data[date_column].values
        if len(vals) > 1 and not np.all(vals[:-1] <= vals[1:]):
            raise ValueError(
                f"Date column '{date_column}' is not sorted in ascending order. "
                f"Sort first with: data = data.sort_values('{date_column}').reset_index(drop=True)"
            )
    n = len(data)
    if not isinstance(v, (int, np.integer)) or v < 2:
        raise ValueError(f"v must be an integer >= 2, got {v}")
    if v > n:
        raise ValueError(f"v={v} exceeds number of rows ({n})")

    def _rows(p, name):
        if isinstance(p, (int, np.integer)):
            rows = int(p)
        else:
            if date_column is None:
                raise ValueError(f"{name} given as a period requires date_column")
            rows = parse_period(p, data, date_column)
        if rows < 0:
            raise ValueError(f"{name} must be non-negative, got {p}")
        return rows

    purge_n, embargo_n = _rows(purge, "purge"), _rows(embargo, "embargo")

    idx = np.arange(n)
    splits = []
    for i, block in enumerate(np.array_split(idx, v), start=1):
        lo, hi = int(block[0]), int(block[-1])
        drop = (idx >= lo - purge_n) & (idx <= hi + embargo_n)
        splits.append(RSplit(Split(data=data, in_id=idx[~drop], out_id=block, id=f"Fold{i:02d}")))
    return PurgedCV(splits, v, purge_n, embargo_n)
