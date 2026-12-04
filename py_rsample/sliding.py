"""rsample sliding resamples: ``sliding_window``, ``sliding_index``, ``sliding_period``.

The windows follow tidymodels ``rsample::sliding_*`` (which calls ``slider``).
``sliding_window`` counts rows. ``sliding_index`` places each window on the
index value, so repeated index values stay in the same set. ``sliding_period``
first bins a datetime index into ``period`` groups (warp distances from
1970-01-01, or from ``origin``) and then slides over those groups, one split
per group rather than per row.

``Inf`` lookback is an expanding window. ``assess_start`` greater than 1 leaves
a gap before the assessment set. ``complete=False`` keeps the short windows at
the start. ``skip`` drops that many finished slices and then ``step`` keeps
every step-th slice. An assessment range that lands in a hole in the index is
an empty assessment set, matching rsample; a range that runs past the last
index is omitted.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)
from py_rsample.split import RSplit, Split

_PERIODS = (
    "year",
    "quarter",
    "month",
    "week",
    "day",
    "hour",
    "minute",
    "second",
    "millisecond",
)
_SUBDAY_NS = {
    "hour": 3_600_000_000_000,
    "minute": 60_000_000_000,
    "second": 1_000_000_000,
    "millisecond": 1_000_000,
}
_OFFSET_RE = re.compile(
    r"^(\d+)\s*(year|month|week|day|hour|minute|second)s?$",
    re.IGNORECASE,
)
_Window = Union[np.ndarray, None]
_Pair = Tuple[np.ndarray, np.ndarray]


class SlidingResamples:
    """Iterable of ``RSplit`` objects produced by a sliding resampler.

    ``fit_resamples`` and the other tune loops iterate this the same way they
    iterate ``TimeSeriesCV``. ``audit_resamples`` treats it as a forward scheme.
    """

    def __init__(self, splits: List[RSplit], *, kind: str, params: Dict[str, Any]):
        self.splits = splits
        self.kind = kind
        self.params = params

    def __iter__(self):
        return iter(self.splits)

    def __len__(self) -> int:
        return len(self.splits)

    def __getitem__(self, idx):
        return self.splits[idx]

    def __repr__(self) -> str:
        params = self.params
        extra = ""
        if self.kind == "sliding_period":
            extra = f", period={params['period']!r}"
        return (
            f"SlidingResamples({self.kind}, {len(self.splits)} splits, "
            f"lookback={params['lookback']!r}, assess_start={params['assess_start']!r}, "
            f"assess_stop={params['assess_stop']!r}{extra})"
        )


def sliding_window(
    data: pd.DataFrame,
    *,
    lookback: Union[int, float] = 0,
    assess_start: Union[int, float] = 1,
    assess_stop: Union[int, float] = 1,
    complete: bool = True,
    step: int = 1,
    skip: int = 0,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> SlidingResamples:
    """Slide a fixed-width row window across ``data``.

    The current row is always in the analysis set, plus ``lookback`` rows
    before it. The assessment set is rows ``assess_start`` through
    ``assess_stop`` after the current row (both ends included). ``lookback``
    and ``assess_stop`` may be ``math.inf`` (expanding analysis, or assessment
    through the last row).

    Args:
        data: Frame in the order the windows should see. Row position is the
            index; a repeated date can fall on both sides of a cut.
        lookback: Rows before the current row. ``0`` is the current row only.
            ``math.inf`` keeps every preceding row.
        assess_start: First assessment row after the current row. ``1`` is the
            next row. Larger values open a gap.
        assess_stop: Last assessment row after the current row.
        complete: Drop analysis windows that do not contain ``lookback`` rows.
        step: Keep every step-th slice after ``skip``.
        skip: Drop this many leading slices. Applied before ``step``.
        target: Optional outcome column. NaN rows are dropped when
            ``drop_na_target`` is true.
        drop_na_target: Drop NaN-target rows (default True).

    Returns:
        ``SlidingResamples`` of ``RSplit``. Empty when no slice has both a
        realised analysis window and a realised assessment window.
    """
    frame = _prepare_frame(data, target, drop_na_target)
    lookback_n = _count_arg("lookback", lookback, allow_zero=True, allow_inf=True)
    assess_start_n = _count_arg("assess_start", assess_start, allow_zero=False, allow_inf=False)
    assess_stop_n = _count_arg("assess_stop", assess_stop, allow_zero=False, allow_inf=True)
    _check_assess_order(assess_start_n, assess_stop_n)
    complete_flag = _check_bool(complete)
    step_n = _count_arg("step", step, allow_zero=False, allow_inf=False)
    skip_n = _count_arg("skip", skip, allow_zero=True, allow_inf=False)

    n = len(frame)
    id_in = _positional_windows(n, before=lookback_n, after=0, complete=complete_flag)
    id_out = _positional_windows(n, before=-assess_start_n, after=assess_stop_n, complete=True)
    pairs = _apply_skip_step(_pairs(id_in, id_out), skip_n, step_n)
    params = {
        "lookback": lookback_n,
        "assess_start": assess_start_n,
        "assess_stop": assess_stop_n,
        "complete": complete_flag,
        "step": step_n,
        "skip": skip_n,
    }
    return _build(frame, pairs, kind="sliding_window", params=params)


def sliding_index(
    data: pd.DataFrame,
    index: str,
    *,
    lookback: Any = 0,
    assess_start: Any = 1,
    assess_stop: Any = 1,
    complete: bool = True,
    step: int = 1,
    skip: int = 0,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> SlidingResamples:
    """Slide relative to an index column.

    Analysis rows are those with index in ``[anchor - lookback, anchor]``.
    Assessment rows are those in ``[anchor + assess_start, anchor + assess_stop]``.
    Rows that share an index value are one anchor and are never split across
    the two sets. On a datetime index an integer offset is a number of days
    (R ``Date``). Pass a ``Timedelta`` for an exact duration or a
    ``DateOffset`` for calendar months and years. On a numeric index the
    offset is subtracted in the index's own units. ``math.inf`` lookback or
    ``assess_stop`` is unbounded.

    One slice is emitted per row of a repeated anchor (rsample does the same).
    Each of those slices contains the same rows.
    """
    frame = _prepare_frame(data, target, drop_na_target)
    values, kind = _index_values(frame, index, require_datetime=False)
    lookback_off = _prepare_offset("lookback", lookback, kind, allow_zero=True, allow_inf=True)
    assess_start_off = _prepare_offset(
        "assess_start", assess_start, kind, allow_zero=False, allow_inf=False
    )
    assess_stop_off = _prepare_offset(
        "assess_stop", assess_stop, kind, allow_zero=False, allow_inf=True
    )
    _check_assess_order(assess_start_off, assess_stop_off)
    complete_flag = _check_bool(complete)
    step_n = _count_arg("step", step, allow_zero=False, allow_inf=False)
    skip_n = _count_arg("skip", skip, allow_zero=True, allow_inf=False)

    id_in = _index_windows(values, before=lookback_off, after=0, complete=complete_flag)
    id_out = _index_windows(
        values, before=_negate_offset(assess_start_off), after=assess_stop_off, complete=True
    )
    pairs = _apply_skip_step(_pairs(id_in, id_out), skip_n, step_n)
    params = {
        "index": index,
        "lookback": lookback_off,
        "assess_start": assess_start_off,
        "assess_stop": assess_stop_off,
        "complete": complete_flag,
        "step": step_n,
        "skip": skip_n,
    }
    return _build(frame, pairs, kind="sliding_index", params=params)


def sliding_period(
    data: pd.DataFrame,
    index: str,
    period: str,
    *,
    lookback: Union[int, float] = 0,
    assess_start: Union[int, float] = 1,
    assess_stop: Union[int, float] = 1,
    complete: bool = True,
    step: int = 1,
    skip: int = 0,
    every: int = 1,
    origin: Any = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> SlidingResamples:
    """Slide over datetime periods, one split per period group.

    ``period`` is one of ``year``, ``quarter``, ``month``, ``week``, ``day``,
    ``hour``, ``minute``, ``second``, ``millisecond``. ``every`` joins that
    many periods into one group (``quarter`` is three months, ``week`` is
    seven days from ``origin``). The default origin is 1970-01-01 in the
    index timezone, a Thursday, so weeks match warp's ``floor_date(week_start=4)``.

    ``lookback``, ``assess_start``, and ``assess_stop`` count groups, not
    rows. Every row whose date falls in a selected group is included, so a
    panel date is wholly in training, wholly in assessment, or in neither.
    Analysis groups are at or before the anchor group, so training dates are
    not after the anchor period.
    """
    frame = _prepare_frame(data, target, drop_na_target)
    _index_values(frame, index, require_datetime=True)
    period_name = _check_period(period)
    every_n = _count_arg("every", every, allow_zero=False, allow_inf=False)
    lookback_n = _count_arg("lookback", lookback, allow_zero=True, allow_inf=True)
    assess_start_n = _count_arg("assess_start", assess_start, allow_zero=False, allow_inf=False)
    assess_stop_n = _count_arg("assess_stop", assess_stop, allow_zero=False, allow_inf=True)
    _check_assess_order(assess_start_n, assess_stop_n)
    complete_flag = _check_bool(complete)
    step_n = _count_arg("step", step, allow_zero=False, allow_inf=False)
    skip_n = _count_arg("skip", skip, allow_zero=True, allow_inf=False)

    groups = _period_distance(frame[index], period_name, every_n, origin)
    id_in = _period_windows(groups, before=lookback_n, after=0, complete=complete_flag)
    id_out = _period_windows(groups, before=-assess_start_n, after=assess_stop_n, complete=True)
    pairs = _apply_skip_step(_pairs(id_in, id_out), skip_n, step_n)
    params = {
        "index": index,
        "period": period_name,
        "lookback": lookback_n,
        "assess_start": assess_start_n,
        "assess_stop": assess_stop_n,
        "complete": complete_flag,
        "step": step_n,
        "skip": skip_n,
        "every": every_n,
        "origin": origin,
    }
    return _build(frame, pairs, kind="sliding_period", params=params)


def _prepare_frame(data: pd.DataFrame, target: Optional[str], drop_na_target: bool) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"data must be a DataFrame, got {type(data).__name__}")
    drop = _resolve_drop_na_target(drop_na_target, target, stacklevel=4)
    if target is not None and drop:
        data = _filter_nan_target(data, target, drop, stacklevel=4)
    return data


def _build(
    data: pd.DataFrame, pairs: Sequence[_Pair], *, kind: str, params: Dict[str, Any]
) -> SlidingResamples:
    ids = _slice_ids(len(pairs))
    splits: List[RSplit] = []
    for i, (inn, out) in enumerate(pairs):
        split = Split(
            data=data,
            in_id=np.array(inn, dtype=np.int64, copy=True),
            out_id=np.array(out, dtype=np.int64, copy=True),
            id=ids[i],
        )
        splits.append(RSplit(split, rsplit_class=f"{kind}_split", split_args=dict(params)))
    return SlidingResamples(splits, kind=kind, params=params)


def _slice_ids(n: int) -> List[str]:
    """Match rsample ``names0``: Slice1..Slice9, then Slice01..Slice10."""
    if n < 1:
        return []
    width = len(str(n))
    return [f"Slice{i:0{width}d}" for i in range(1, n + 1)]


def _pairs(id_in: Sequence[_Window], id_out: Sequence[_Window]) -> List[_Pair]:
    pairs: List[_Pair] = []
    for inn, out in zip(id_in, id_out):
        if inn is None or out is None:
            continue
        pairs.append((inn, out))
    return pairs


def _apply_skip_step(pairs: List[_Pair], skip: int, step: int) -> List[_Pair]:
    if skip:
        pairs = pairs[skip:]
    if step != 1:
        pairs = pairs[::step]
    return pairs


def _positional_windows(
    n: int, *, before: Union[int, float], after: Union[int, float], complete: bool
) -> List[_Window]:
    """slider ``slide()`` indices. ``None`` marks a window ``complete`` dropped.

    ``before`` may be negative (assessment starts after the anchor). ``math.inf``
    is an open end. ``after`` for the analysis set is ``0``.
    """
    out: List[_Window] = [None] * n
    if n == 0:
        return out
    before_unbounded = _is_pos_inf(before)
    after_unbounded = _is_pos_inf(after)
    before_n = 0 if before_unbounded else int(before)
    after_n = 0 if after_unbounded else int(after)
    if before_n < 0 and not after_unbounded and abs(before_n) > after_n:
        raise ValueError(
            f"assess_start ({abs(before_n)}) must be less than or equal to assess_stop ({after_n})"
        )

    iter_min = 0
    iter_max = n
    if complete:
        if before_n >= 0 and not before_unbounded:
            iter_min += before_n
        if after_n >= 0 and not after_unbounded:
            iter_max -= after_n
    offset = before_n if (complete and before_n >= 0 and not before_unbounded) else 0
    if before_unbounded:
        start = 0
        start_step = 0
    else:
        start = offset - before_n
        start_step = 1
    if after_unbounded:
        stop = n - 1
        stop_step = 0
    else:
        stop = offset + after_n
        stop_step = 1

    i = iter_min
    while i < iter_max:
        window_start = start if start > 0 else 0
        window_stop = stop if stop < n else n - 1
        if window_stop < window_start:
            out[i] = np.array([], dtype=np.int64)
        else:
            out[i] = np.arange(window_start, window_stop + 1, dtype=np.int64)
        start += start_step
        stop += stop_step
        i += 1
    return out


def _index_windows(values: np.ndarray, *, before: Any, after: Any, complete: bool) -> List[_Window]:
    """slider ``slide_index()`` indices, one entry per row (peers share a window)."""
    n = len(values)
    out: List[_Window] = [None] * n
    if n == 0:
        return out
    anchor_pos = np.concatenate(([0], np.flatnonzero(values[1:] != values[:-1]) + 1))
    anchors = values[anchor_pos]
    n_unique = len(anchors)
    before_unbounded = _is_pos_inf(before)
    after_unbounded = _is_pos_inf(after)
    first = values[0]
    last = values[-1]

    for j in range(n_unique):
        anchor = anchors[j]
        start_bound = None if before_unbounded else _shift_anchor(anchor, before, -1)
        stop_bound = None if after_unbounded else _shift_anchor(anchor, after, 1)
        if complete:
            if start_bound is not None and start_bound < first:
                continue
            if stop_bound is not None and stop_bound > last:
                continue
        left = 0 if start_bound is None else int(np.searchsorted(values, start_bound, side="left"))
        right = n if stop_bound is None else int(np.searchsorted(values, stop_bound, side="right"))
        window = np.arange(left, right, dtype=np.int64)
        peer_end = int(anchor_pos[j + 1]) if j + 1 < n_unique else n
        for row in range(int(anchor_pos[j]), peer_end):
            out[row] = window
    return out


def _period_windows(
    groups: np.ndarray, *, before: Union[int, float], after: Union[int, float], complete: bool
) -> List[_Window]:
    """slider ``slide_period()`` indices, one entry per period group."""
    n_rows = len(groups)
    if n_rows == 0:
        return []
    anchor_pos = np.concatenate(([0], np.flatnonzero(groups[1:] != groups[:-1]) + 1))
    unique = groups[anchor_pos]
    n_unique = len(unique)
    before_unbounded = _is_pos_inf(before)
    after_unbounded = _is_pos_inf(after)
    before_n = 0 if before_unbounded else int(before)
    after_n = 0 if after_unbounded else int(after)
    starts = None if before_unbounded else unique - before_n
    stops = None if after_unbounded else unique + after_n

    keep = np.ones(n_unique, dtype=bool)
    if complete and n_unique:
        first = unique[0]
        last = unique[-1]
        if starts is not None:
            keep &= starts >= first
        if stops is not None:
            keep &= stops <= last

    result: List[_Window] = [None] * n_unique
    for j in range(n_unique):
        if not keep[j]:
            continue
        lo = None if starts is None else starts[j]
        hi = None if stops is None else stops[j]
        left = 0 if lo is None else int(np.searchsorted(groups, lo, side="left"))
        right = n_rows if hi is None else int(np.searchsorted(groups, hi, side="right"))
        result[j] = np.arange(left, right, dtype=np.int64)
    return result


def _period_distance(index: pd.Series, period: str, every: int, origin: Any) -> np.ndarray:
    """Warp distances. ``quarter`` is months with ``every * 3``; ``week`` is days with ``every * 7``."""
    stamps = pd.DatetimeIndex(index)
    if stamps.isna().any():
        raise ValueError("index cannot contain missing values")
    origin_ts = _resolve_origin(stamps, origin)
    if period == "quarter":
        period = "month"
        every *= 3
    elif period == "week":
        period = "day"
        every *= 7

    if period == "year":
        offset = stamps.year.to_numpy(dtype=np.int64) - 1970
        offset = offset - (int(origin_ts.year) - 1970)
    elif period == "month":
        offset = (stamps.year.to_numpy(dtype=np.int64) - 1970) * 12 + (
            stamps.month.to_numpy(dtype=np.int64) - 1
        )
        offset = offset - ((int(origin_ts.year) - 1970) * 12 + (int(origin_ts.month) - 1))
    elif period == "day":
        local = _clock_face(stamps)
        origin_local = _clock_face(pd.DatetimeIndex([origin_ts]))[0]
        delta_days = local.normalize() - pd.Timestamp(origin_local).normalize()
        offset = np.asarray(delta_days.days, dtype=np.int64)
    else:
        unit = _SUBDAY_NS[period]
        delta_ns = (stamps - origin_ts).to_numpy(dtype="timedelta64[ns]").astype(np.int64)
        offset = delta_ns // unit
    if every == 1:
        return np.asarray(offset, dtype=np.int64)
    return np.floor_divide(np.asarray(offset), every).astype(np.int64)


def _clock_face(stamps: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Local clock time as a naive index, so calendar units follow the index timezone."""
    if stamps.tz is not None:
        return stamps.tz_localize(None)
    return stamps


def _resolve_origin(stamps: pd.DatetimeIndex, origin: Any) -> pd.Timestamp:
    tz = stamps.tz
    if origin is None:
        return pd.Timestamp("1970-01-01", tz=tz)
    try:
        ts = pd.Timestamp(origin)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"origin must be a datetime, got {origin!r}") from exc
    if pd.isna(ts):
        raise ValueError("origin cannot be missing")
    if tz is None:
        if ts.tzinfo is not None:
            raise ValueError("origin is timezone-aware but the index is naive")
        return ts
    if ts.tzinfo is None:
        return ts.tz_localize(tz)
    if str(ts.tz) != str(tz):
        raise ValueError(f"origin timezone {ts.tz} does not match the index timezone {tz}")
    return ts


def _index_values(
    data: pd.DataFrame, index: str, *, require_datetime: bool
) -> Tuple[np.ndarray, str]:
    if not isinstance(index, str) or index not in data.columns:
        available = list(data.columns) if isinstance(data, pd.DataFrame) else []
        raise ValueError(
            f"index must name exactly one column in data. "
            f"Got {index!r}. Available columns: {available}"
        )
    series = data[index]
    if require_datetime and not pd.api.types.is_datetime64_any_dtype(series):
        raise ValueError(
            f"sliding_period index '{index}' must be a datetime column, got {series.dtype}"
        )
    if pd.api.types.is_datetime64_any_dtype(series):
        stamps = pd.DatetimeIndex(series)
        if stamps.isna().any():
            raise ValueError(f"index '{index}' cannot contain missing values")
        if stamps.tz is not None:
            values = stamps.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
        else:
            values = stamps.to_numpy(dtype="datetime64[ns]")
        kind = "datetime"
    elif pd.api.types.is_numeric_dtype(series):
        if series.isna().any():
            raise ValueError(f"index '{index}' cannot contain missing values")
        values = pd.to_numeric(series).to_numpy()
        kind = "numeric"
    else:
        raise ValueError(f"index '{index}' must be numeric or datetime, got {series.dtype}")
    if len(values) > 1:
        if kind == "datetime":
            decreasing = np.diff(values) < np.timedelta64(0, "ns")
        else:
            decreasing = np.diff(values.astype(np.float64)) < 0
        if bool(np.any(decreasing)):
            raise ValueError(
                f"index '{index}' must be increasing. Duplicate values are allowed. "
                f"Sort the data first."
            )
    return values, kind


def _shift_anchor(anchor: Any, offset: Any, sign: int) -> Any:
    if isinstance(offset, (int, np.integer, float, np.floating)) and not isinstance(offset, bool):
        if isinstance(anchor, np.datetime64):
            if offset != 0:
                raise ValueError(
                    f"datetime anchors only accept a zero integer offset, got {offset!r}"
                )
            return anchor
        return anchor + sign * offset
    ts = pd.Timestamp(anchor)
    if isinstance(offset, pd.DateOffset):
        moved = ts + offset if sign > 0 else ts - offset
    elif isinstance(offset, pd.Timedelta):
        moved = ts + sign * offset
    else:
        raise ValueError(f"Cannot apply offset {offset!r}")
    return moved.to_numpy()


def _negate_offset(offset: Any) -> Any:
    """Assessment ``.before = -assess_start`` from slider."""
    if _is_pos_inf(offset):
        raise ValueError("assess_start cannot be infinite")
    if isinstance(offset, (int, np.integer)) and not isinstance(offset, bool):
        return -int(offset)
    if isinstance(offset, pd.Timedelta):
        return -offset
    if isinstance(offset, pd.DateOffset):
        return _negate_date_offset(offset)
    raise ValueError(f"Cannot negate offset {offset!r}")


def _negate_date_offset(offset: pd.DateOffset) -> pd.DateOffset:
    kwargs = {}
    for key in (
        "years",
        "months",
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "nanoseconds",
    ):
        value = getattr(offset, key, None)
        if value:
            kwargs[key] = -int(value)
    if not kwargs:
        raise ValueError(f"Cannot negate offset {offset!r}")
    return pd.DateOffset(**kwargs)


def _prepare_offset(name: str, value: Any, kind: str, *, allow_zero: bool, allow_inf: bool) -> Any:
    value = _unwrap_scalar(name, value)
    if allow_inf and _is_pos_inf(value):
        return math.inf
    if kind == "numeric":
        return _count_arg(name, value, allow_zero=allow_zero, allow_inf=False)
    if isinstance(value, pd.DateOffset):
        _check_date_offset_sign(name, value, allow_zero=allow_zero)
        return value
    if isinstance(value, np.timedelta64):
        value = pd.Timedelta(value)
    if isinstance(value, pd.Timedelta):
        if value < pd.Timedelta(0) or (value == pd.Timedelta(0) and not allow_zero):
            raise ValueError(
                f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {value}"
            )
        return value
    if isinstance(value, str):
        return _parse_offset_string(name, value, allow_zero=allow_zero)
    if _is_integerish(value):
        count = int(value)
        if count < 0 or (count == 0 and not allow_zero):
            raise ValueError(
                f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {count}"
            )
        if count == 0:
            return 0
        # np.timedelta64 avoids NumPy 2's deprecated generic-unit Timedelta(days=).
        return pd.Timedelta(np.timedelta64(count, "D"))
    raise ValueError(
        f"{name} must be an integer, Timedelta, DateOffset, or period string, got {value!r}"
    )


def _parse_offset_string(
    name: str, text: str, *, allow_zero: bool
) -> Union[pd.Timedelta, pd.DateOffset]:
    match = _OFFSET_RE.match(text.strip())
    if match is None:
        raise ValueError(
            f"{name} period string '{text}' is invalid. "
            "Use 'N year(s)', 'N month(s)', 'N week(s)', 'N day(s)', "
            "'N hour(s)', 'N minute(s)', or 'N second(s)'."
        )
    count = int(match.group(1))
    unit = match.group(2).lower()
    if count == 0 and not allow_zero:
        raise ValueError(f"{name} must be positive, got {text!r}")
    if unit in ("year", "month"):
        key = "years" if unit == "year" else "months"
        return pd.DateOffset(**{key: count})
    unit_code = {"week": "W", "day": "D", "hour": "h", "minute": "m", "second": "s"}[unit]
    return pd.Timedelta(np.timedelta64(count, unit_code))


def _check_date_offset_sign(name: str, offset: pd.DateOffset, *, allow_zero: bool) -> None:
    pieces = []
    for key in (
        "years",
        "months",
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "microseconds",
        "nanoseconds",
    ):
        value = getattr(offset, key, None)
        if value:
            pieces.append(int(value))
    if not pieces:
        if not allow_zero:
            raise ValueError(f"{name} must be positive, got {offset!r}")
        return
    if any(piece < 0 for piece in pieces) or (
        not allow_zero and all(piece == 0 for piece in pieces)
    ):
        raise ValueError(f"{name} must be positive, got {offset!r}")


def _check_assess_order(start: Any, stop: Any) -> None:
    if _offset_gt(start, stop):
        raise ValueError(
            f"assess_start ({start!r}) must be less than or equal to assess_stop ({stop!r})"
        )


def _offset_gt(start: Any, stop: Any) -> bool:
    if _is_pos_inf(start) and _is_pos_inf(stop):
        return False
    if _is_pos_inf(start):
        return True
    if _is_pos_inf(stop):
        return False
    if isinstance(start, (int, np.integer)) and isinstance(stop, (int, np.integer)):
        return int(start) > int(stop)
    base = pd.Timestamp("2001-06-15")
    return _shift_anchor(base.to_datetime64(), start, 1) > _shift_anchor(
        base.to_datetime64(), stop, 1
    )


def _count_arg(name: str, value: Any, *, allow_zero: bool, allow_inf: bool) -> Union[int, float]:
    value = _unwrap_scalar(name, value)
    if allow_inf and _is_pos_inf(value):
        return math.inf
    if isinstance(value, bool) or not _is_integerish(value):
        raise ValueError(
            f"{name} must be an integer{' or Inf' if allow_inf else ''}, got {value!r}"
        )
    number = int(value)
    if number < 0 or (number == 0 and not allow_zero):
        need = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {need}, got {number}")
    return number


def _check_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"complete must be True or False, got {value!r}")


def _check_period(period: Any) -> str:
    if not isinstance(period, str):
        raise ValueError(f"period must be one of {list(_PERIODS)}, got {period!r}")
    name = period.strip().lower()
    if name not in _PERIODS:
        raise ValueError(f"period must be one of {list(_PERIODS)}, got {period!r}")
    return name


def _unwrap_scalar(name: str, value: Any) -> Any:
    if isinstance(value, (list, tuple, set, pd.Series, np.ndarray)):
        array = np.asarray(value, dtype=object)
        if array.size != 1:
            raise ValueError(f"{name} must have size 1, got {array.size}")
        return array.reshape(-1)[0]
    return value


def _is_integerish(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value)) and float(value) == int(value)
    return False


def _is_pos_inf(value: Any) -> bool:
    if isinstance(value, (bool, pd.Timestamp, pd.Timedelta, pd.DateOffset)):
        return False
    if isinstance(value, (int, np.integer)):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isinf(number) and number > 0
