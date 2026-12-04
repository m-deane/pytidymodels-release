"""Inner analysis/calibration split of an rsample analysis set.

Mirrors ``rsample::internal_calibration_split()``. A post-processor is fit on
predictions from rows the model did not train on, and those rows are taken
from the outer analysis set. The outer assessment set is not in the result.

Time-ordered resamples (sliding windows, rolling and expanding
``time_series_cv``, walk-forward, ``initial_time_split``, and time validation
splits) keep chronological order. Random resamples (v-fold, and a bootstrap
split marked ``boot_split``) draw a Monte Carlo cut. This library has no
``bootstraps()`` constructor; pass ``split_args={"kind": "boot_split"}`` for
that branch.

The result is an :class:`InternalCalibrationSplit` built with
``make_splits`` (bootstrap draws, which repeat rows, are built directly).
``calibration()`` returns the inner holdout. ``assessment()`` raises, matching
rsample, so those rows are not read as the model assessment set.

``manual_rset`` has no method: a hand-built resample does not record which
rule produced it.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from py_rsample.manual import ManualRSet, make_splits
from py_rsample.sliding import (
    SlidingResamples,
    _index_values,
    _index_windows,
    _negate_offset,
    _pairs,
    _period_distance,
    _period_windows,
    _positional_windows,
)
from py_rsample.split import RSplit, Split
from py_rsample.time_series_cv import TimeSeriesCV
from py_rsample.validation_split import InitialValidationSplit, ValidationSet, _strata_labels
from py_rsample.vfold_cv import VFoldCV
from py_rsample.walk_forward_cv import WalkForwardCV

_ONE_ROW = (
    "This set cannot be split into an analysis and a calibration set as there "
    "is only one row; creating an empty calibration set."
)
_ONE_ROW_TRAINING = (
    "This set cannot be split into a training and a calibration set as there "
    "is only one row; creating an empty calibration set."
)
_CANNOT = "Cannot create calibration split; creating an empty calibration set."

_CLASSES = {
    "vfold_split": (
        "vfold_split_cal",
        "internal_calibration_split",
        "vfold_split",
        "rsplit",
    ),
    "group_vfold_split": (
        "group_vfold_split_cal",
        "internal_calibration_split",
        "group_vfold_split",
        "vfold_split",
        "rsplit",
    ),
    "boot_split": (
        "boot_split_cal",
        "internal_calibration_split",
        "boot_split",
        "rsplit",
    ),
    "group_boot_split": (
        "group_boot_split_cal",
        "internal_calibration_split",
        "group_boot_split",
        "boot_split",
        "rsplit",
    ),
    "mc_split": (
        "mc_split_cal",
        "internal_calibration_split",
        "mc_split",
        "rsplit",
    ),
    "group_mc_split": (
        "group_mc_split_cal",
        "internal_calibration_split",
        "group_mc_split",
        "mc_split",
        "rsplit",
    ),
    "val_split": (
        "val_split_cal",
        "internal_calibration_split",
        "val_split",
        "rsplit",
    ),
    "group_val_split": (
        "group_val_split_cal",
        "internal_calibration_split",
        "group_val_split",
        "val_split",
        "rsplit",
    ),
    "time_val_split": (
        "time_val_split_cal",
        "internal_calibration_split",
        "time_val_split",
        "val_split",
        "rsplit",
    ),
    "sliding_window_split": (
        "sliding_window_split_cal",
        "internal_calibration_split",
        "sliding_window_split",
        "rsplit",
    ),
    "sliding_index_split": (
        "sliding_index_split_cal",
        "internal_calibration_split",
        "sliding_index_split",
        "rsplit",
    ),
    "sliding_period_split": (
        "sliding_period_split_cal",
        "internal_calibration_split",
        "sliding_period_split",
        "rsplit",
    ),
    "initial_time_split": (
        "initial_time_split_cal",
        "internal_calibration_split",
        "initial_time_split",
        "initial_split",
        "rsplit",
    ),
    "time_series_split": (
        "time_series_split_cal",
        "internal_calibration_split",
        "time_series_split",
        "rsplit",
    ),
    "walk_forward_split": (
        "walk_forward_split_cal",
        "internal_calibration_split",
        "walk_forward_split",
        "rsplit",
    ),
    "initial_validation_split": (
        "initial_validation_split_cal",
        "internal_calibration_split",
        "mc_split",
        "rsplit",
    ),
    "initial_validation_time_split": (
        "initial_validation_time_split_cal",
        "internal_calibration_split",
        "rsplit",
    ),
}

_TIME_KINDS = {
    "sliding_window_split",
    "sliding_index_split",
    "sliding_period_split",
    "initial_time_split",
    "time_val_split",
    "time_series_split",
    "walk_forward_split",
    "initial_validation_time_split",
}
_GROUP_KINDS = {"group_vfold_split", "group_mc_split", "group_val_split", "group_boot_split"}
_RANDOM_KINDS = {
    "vfold_split",
    "mc_split",
    "val_split",
    "boot_split",
    "initial_validation_split",
}


class _Unsplittable(Exception):
    """The analysis set cannot be carved into two non-empty roles."""


class InternalCalibrationSplit(RSplit):
    """Analysis/calibration split produced by ``internal_calibration_split``.

    ``analysis()`` / ``training()`` return the rows the model may train on.
    ``calibration()`` returns the rows a post-processor may fit on.
    ``assessment()`` raises. ``testing()`` still returns the calibration rows,
    because it is this library's accessor for ``out_id``.
    """

    def __init__(
        self, split: Split, *, classes: Tuple[str, ...], extra_class: Optional[str] = None
    ):
        super().__init__(split, extra_class=extra_class)
        self.classes = tuple(classes)

    def calibration(self) -> pd.DataFrame:
        """Rows held out of the inner analysis set, for fitting a post-processor."""
        return self.testing()

    def assessment(self) -> pd.DataFrame:
        """Not available: the calibration rows are not an assessment set."""
        raise ValueError(
            "Internal calibration splits are designed to only return analysis and calibration sets."
        )

    def __repr__(self) -> str:
        n_in = len(self._split.in_id)
        n_out = len(self._split.out_id)
        n_all = len(self._split.data)
        return f"<Analysis/Calibration/Total>\n<{n_in}/{n_out}/{n_all}>"


def internal_calibration_split(x, split_args=None, *, seed=None):
    """Carve an analysis set into an inner analysis set and a calibration set.

    ``x`` is one rsplit, or an :class:`~py_rsample.validation_split.InitialValidationSplit`.
    A resample collection (``vfold_cv``, ``sliding_window``, ``manual_rset``, ...)
    is rejected: pass one of its splits plus ``get_split_args(resamples)``.

    ``split_args`` is the list rsample stores on the resample (``prop``, ``v``,
    ``lookback``, ``group``, ...). Stamped splits already carry it. Keys in
    ``split_args`` override the stamp. ``seed`` draws the random cuts; time-ordered
    cuts ignore it. ``None`` draws from a fresh generator.

    Args:
        x: One split.
        split_args: Mapping of resample arguments. ``kind`` names the rule when
            the split was not stamped (``vfold_split``, ``boot_split``,
            ``sliding_window_split``, ...).
        seed: Seed for a Monte Carlo or bootstrap cut.

    Returns:
        :class:`InternalCalibrationSplit`. Its data is the outer analysis set
        (the training rows, for a three-way validation split), never the outer
        assessment rows.

    Raises:
        TypeError: ``x`` is a resample collection, a manual rset, or a type with
            no rule.
        ValueError: ``split_args`` is missing a required field such as ``v``.
    """
    if isinstance(x, InitialValidationSplit):
        return _from_initial_validation(x, split_args, seed)
    if not isinstance(x, RSplit):
        raise TypeError(
            f"No method for objects of type {type(x).__name__}. "
            "internal_calibration_split() takes one rsplit. "
            "Pass resamples[0] and split_args from get_split_args(resamples). "
            "manual_rset splits have no recorded rule unless split_args['kind'] is set."
        )
    args = _merged_args(x, split_args)
    kind = _kind_of(x, args)
    if kind is None:
        raise TypeError(
            "No method for this rsplit. Set split_args['kind'] to the resample "
            "class (for example 'vfold_split' or 'sliding_window_split')."
        )
    if kind not in _CLASSES:
        raise TypeError(f"No method for objects of class {kind}.")
    rng = _rng(args, seed)
    classes = _CLASSES[kind]
    frame = x.analysis().reset_index(drop=True)
    if kind in _TIME_KINDS:
        return _time_kind(kind, x, frame, args, classes)
    if kind == "group_boot_split" or kind == "boot_split":
        return _boot_kind(kind, x, args, classes, rng)
    if kind in _GROUP_KINDS:
        return _guard(frame, classes, lambda: _group_random(frame, args, classes, rng))
    if kind in _RANDOM_KINDS or kind in _CLASSES:
        return _guard(frame, classes, lambda: _row_random(frame, args, classes, rng, kind))
    raise TypeError(f"No method for objects of class {kind}.")


def calibration(x) -> pd.DataFrame:
    """Return the calibration rows of an internal calibration split.

    Args:
        x: Result of ``internal_calibration_split``.

    Returns:
        Calibration rows, in ascending position within the inner split.

    Raises:
        TypeError: ``x`` has no ``calibration()`` method.
    """
    method = getattr(x, "calibration", None)
    if not callable(method):
        raise TypeError(f"No method for objects of type {type(x).__name__}.")
    return method()


def get_split_args(x) -> dict:
    """Return the resample arguments ``internal_calibration_split`` consumes.

    On a collection this is the shared rule (``v``, ``prop``, ``lookback``, ...).
    On one stamped split it is that split's copy. ``manual_rset`` has none.

    Args:
        x: A resample collection or one stamped split.

    Returns:
        A new dict. Mutating it does not change the resample.
    """
    if isinstance(x, InitialValidationSplit):
        return {
            "prop": tuple(x.prop),
            "strata": x.strata,
            "breaks": x.breaks,
            "pool": x.pool,
            "time_ordered": x.time_ordered,
        }
    if isinstance(x, ValidationSet):
        kind = "time_val_split" if x.time_ordered else "val_split"
        return {"kind": kind, "prop": tuple(x.prop), "strata": x.strata}
    if isinstance(x, SlidingResamples):
        args = dict(x.params)
        args["kind"] = f"{x.kind}_split"
        return args
    if isinstance(x, TimeSeriesCV):
        return {
            "kind": "time_series_split",
            "initial": x.initial,
            "assess": x.assess,
            "skip": x.skip,
            "lag": x.lag,
            "cumulative": x.cumulative,
        }
    if isinstance(x, VFoldCV):
        if x.splits and x.splits[0].split_args:
            return dict(x.splits[0].split_args)
        return {"v": x.v, "strata": x.strata}
    if isinstance(x, WalkForwardCV):
        if x.splits and x.splits[0].split_args:
            return dict(x.splits[0].split_args)
        return {"kind": "walk_forward_split"}
    if isinstance(x, ManualRSet):
        raise TypeError(
            "manual_rset does not record how its splits were built. "
            "Pass split_args with a 'kind' when calling internal_calibration_split "
            "on one of its splits."
        )
    if isinstance(x, RSplit):
        if x.split_args:
            return dict(x.split_args)
        if x.rsplit_class:
            return {"kind": x.rsplit_class}
        raise TypeError(
            "This rsplit has no split_args. Pass them explicitly, or build the "
            "split with vfold_cv, sliding_window, time_series_cv, or the validation helpers."
        )
    raise TypeError(f"No split_args for objects of type {type(x).__name__}.")


def _from_initial_validation(split: InitialValidationSplit, split_args, seed):
    args = {
        "prop": tuple(split.prop),
        "strata": split.strata,
        "breaks": split.breaks,
        "pool": split.pool,
    }
    if split_args:
        args.update(_require_mapping(split_args))
    frame = split.training().reset_index(drop=True)
    if split.time_ordered or args.get("time_ordered"):
        classes = _CLASSES["initial_validation_time_split"]
        if len(frame) < 2:
            warnings.warn(_ONE_ROW_TRAINING, UserWarning, stacklevel=2)
            return _mock(frame, classes)
        prop = _ratio_prop(args["prop"])
        n_in = int(np.floor(len(frame) * prop))
        if n_in < 1:
            raise ValueError(
                "The training proportion floors to an empty inner analysis set. "
                f"prop ratio is {prop} on {len(frame)} training rows."
            )
        inn = np.arange(n_in, dtype=int)
        out = np.arange(n_in, len(frame), dtype=int)
        return _from_positions(frame, inn, out, classes)
    classes = _CLASSES["initial_validation_split"]
    rng = _rng(args, seed)
    return _guard(frame, classes, lambda: _row_random(frame, args, classes, rng, "val_split"))


def _time_kind(kind: str, outer: RSplit, frame: pd.DataFrame, args: dict, classes):
    if kind in ("sliding_window_split", "sliding_index_split", "sliding_period_split"):
        if len(frame) < 2:
            warnings.warn(_ONE_ROW, UserWarning, stacklevel=2)
            return _mock(frame, classes)
        return _guard(frame, classes, lambda: _sliding(kind, frame, args, classes))
    if kind == "initial_validation_time_split":
        if len(frame) < 2:
            warnings.warn(_ONE_ROW_TRAINING, UserWarning, stacklevel=2)
            return _mock(frame, classes)
        prop = _ratio_prop(args["prop"])
        n_in = int(np.floor(len(frame) * prop))
        if n_in < 1:
            raise ValueError("The training proportion floors to an empty inner analysis set.")
        return _from_positions(
            frame, np.arange(n_in, dtype=int), np.arange(n_in, len(frame), dtype=int), classes
        )
    if kind == "time_val_split":
        prop = _ratio_prop(args["prop"])
        return _guard(frame, classes, lambda: _time_prefix(frame, prop, args.get("lag"), classes))
    if kind == "initial_time_split":
        prop = args.get("prop", 0.75)
        return _guard(
            frame, classes, lambda: _time_prefix(frame, float(prop), args.get("lag"), classes)
        )
    if kind == "time_series_split":
        stored = args.get("prop")
        if stored is None:
            initial = float(args["initial"])
            assess = float(args["assess"])
            series_prop = initial / (initial + assess)
        else:
            series_prop = float(stored)
        return _guard(frame, classes, lambda: _time_prefix(frame, series_prop, 0, classes))
    if kind == "walk_forward_split":
        n_in = len(outer.split.in_id)
        n_out = len(outer.split.out_id)
        prop = n_in / (n_in + n_out)
        return _guard(frame, classes, lambda: _time_prefix(frame, prop, 0, classes))
    raise TypeError(f"No method for objects of class {kind}.")


def _sliding(kind: str, frame: pd.DataFrame, args: dict, classes):
    if kind == "sliding_period_split" and _offset_count(args["lookback"]) < 1:
        raise _Unsplittable("lookback < 1")
    lookback, assess_start, assess_stop = _translated_offsets(
        args["lookback"], args["assess_start"], args["assess_stop"]
    )
    complete = bool(args.get("complete", True))
    if kind == "sliding_window_split":
        id_in = _positional_windows(len(frame), before=lookback, after=0, complete=complete)
        id_out = _positional_windows(
            len(frame), before=-assess_start, after=assess_stop, complete=True
        )
    elif kind == "sliding_index_split":
        values, _value_kind = _index_values(frame, args["index"], require_datetime=False)
        id_in = _index_windows(values, before=lookback, after=0, complete=complete)
        id_out = _index_windows(
            values, before=_negate_offset(assess_start), after=assess_stop, complete=True
        )
    else:
        groups = _period_distance(
            frame[args["index"]], args["period"], int(args.get("every", 1)), args.get("origin")
        )
        id_in = _period_windows(groups, before=lookback, after=0, complete=complete)
        id_out = _period_windows(groups, before=-assess_start, after=assess_stop, complete=True)
    pairs = _pairs(id_in, id_out)
    if not pairs:
        raise _Unsplittable("no complete inner window")
    inn, out = pairs[-1]
    return _from_positions(frame, inn, out, classes)


def _row_random(frame, args, classes, rng, kind: str):
    prop = _random_prop(args, kind)
    labels = _maybe_labels(frame, args)
    inn, out = _mc_positions(len(frame), prop, rng, labels)
    return _from_positions(frame, inn, out, classes)


def _group_random(frame, args, classes, rng):
    group_col = args.get("group")
    if not group_col:
        raise ValueError("group splits require split_args['group'] (the column name).")
    prop = _random_prop(args, "group")
    inn, out = _group_positions(frame, group_col, prop, rng)
    return _from_positions(frame, inn, out, classes)


def _boot_kind(kind: str, outer: RSplit, args: dict, classes, rng: np.random.Generator):
    full = outer.analysis().reset_index(drop=True)
    try:
        if kind == "group_boot_split":
            return _group_bootstrap(outer, args, classes, rng)
        return _row_bootstrap(outer, classes, rng)
    except _Unsplittable:
        warnings.warn(_CANNOT, UserWarning, stacklevel=2)
        return _mock(full, classes)


def _row_bootstrap(outer: RSplit, classes, rng: np.random.Generator):
    """Bootstrap the unique analysis rows. Out-of-bag rows are the calibration set."""
    positions = np.asarray(outer.split.in_id, dtype=int)
    _order = np.sort(np.unique(positions, return_index=True)[1])
    unique_pos = positions[_order]
    frame = outer.split.data.iloc[unique_pos].reset_index(drop=True)
    n = len(frame)
    if n < 2:
        raise _Unsplittable("fewer than 2 unique analysis rows")
    drawn = rng.choice(n, size=n, replace=True)
    seen = np.unique(drawn)
    if len(seen) >= n:
        raise _Unsplittable("bootstrap draw left no out-of-bag rows")
    out = np.setdiff1d(np.arange(n, dtype=int), seen)
    inner = Split(data=frame, in_id=drawn.astype(int, copy=False), out_id=out, id="Split1")
    return InternalCalibrationSplit(inner, classes=classes, extra_class=classes[0])


def _group_bootstrap(outer: RSplit, args: dict, classes, rng: np.random.Generator):
    """Draw groups with replacement. Groups never drawn are the calibration set."""
    group_col = args.get("group")
    if not group_col:
        raise ValueError("group_boot_split requires split_args['group'].")
    positions = np.asarray(outer.split.in_id, dtype=int)
    _order = np.sort(np.unique(positions, return_index=True)[1])
    frame = outer.split.data.iloc[positions[_order]].reset_index(drop=True)
    if group_col not in frame.columns:
        raise ValueError(f"Group column {group_col!r} is not in the analysis set.")
    labels = frame[group_col].to_numpy()
    groups = pd.unique(labels)
    if len(groups) < 2:
        raise _Unsplittable("fewer than 2 groups")
    drawn = rng.choice(len(groups), size=len(groups), replace=True)
    parts = []
    seen = set()
    for index in drawn:
        group = groups[int(index)]
        parts.append(np.flatnonzero(np.array([_same(value, group) for value in labels])))
        seen.add(_hashable(group))
    if len(seen) >= len(groups):
        raise _Unsplittable("group bootstrap left no out-of-bag group")
    in_id = np.concatenate(parts).astype(int, copy=False)
    mask = np.array([_hashable(value) in seen for value in labels], dtype=bool)
    out = np.flatnonzero(~mask)
    if len(out) == 0:
        raise _Unsplittable("group bootstrap left no out-of-bag group")
    inner = Split(data=frame, in_id=in_id, out_id=out, id="Split1")
    return InternalCalibrationSplit(inner, classes=classes, extra_class=classes[0])


def _time_prefix(frame: pd.DataFrame, prop: float, lag, classes):
    """Earliest ``prop`` of ``frame`` is analysis; the tail is calibration.

    A lag of 1 or more rows, the rsample forecast horizon, is left out of both
    roles. A lag in ``(-1, 1)`` is dropped, matching ``initial_time_split``.
    """
    n = len(frame)
    if n < 2:
        raise _Unsplittable("fewer than 2 rows")
    lag_rows = 0 if lag is None else int(lag)
    if -1 < lag_rows < 1:
        lag_rows = 0
    if lag_rows < 0:
        raise ValueError(f"lag must be non-negative, got {lag_rows}.")
    if not (0.0 < float(prop) < 1.0):
        raise ValueError(f"prop must be in (0, 1), got {prop}.")
    n_in = int(np.floor(n * float(prop)))
    if n_in < 1 or n_in + lag_rows >= n:
        raise _Unsplittable("no rows left for calibration")
    inn = np.arange(n_in, dtype=int)
    out = np.arange(n_in + lag_rows, n, dtype=int)
    return _from_positions(frame, inn, out, classes)


def _translate_window(lookback, assess_start, assess_stop) -> Tuple[int, int, int]:
    """Shrink a sliding window so it fits inside the outer analysis length.

    This is rsample's ``translate_window_definition``: the inner analysis and
    calibration lengths are the outer analysis/assessment shares of the
    analysis length, rounded up, then trimmed so they sum to that length.
    """
    lookback_n = float(lookback)
    start_n = float(assess_start)
    stop_n = float(assess_stop)
    length_window = lookback_n + 1.0 + stop_n
    length_analysis = lookback_n + 1.0
    if length_window <= 0 or length_analysis <= 0:
        raise _Unsplittable("window length is not positive")
    prop_analysis = length_analysis / length_window
    prop_assess = (stop_n - start_n + 1.0) / length_window
    length_inner = int(math.ceil(prop_analysis * length_analysis))
    length_cal = int(math.ceil(prop_assess * length_analysis))
    if length_inner + length_cal > length_analysis:
        if length_cal > 1:
            length_cal -= 1
        else:
            length_inner -= 1
    new_lookback = int(length_inner - 1)
    new_stop = int(length_analysis - length_inner)
    new_start = int(new_stop - length_cal + 1)
    if new_lookback < 0 or new_start < 1 or new_start > new_stop:
        raise _Unsplittable("translated window is empty")
    return new_lookback, new_start, new_stop


def _translated_offsets(lookback, assess_start, assess_stop):
    """Translate a window, then put the new bounds back in the original unit."""
    counts = [_offset_count(value) for value in (lookback, assess_start, assess_stop)]
    new_lookback, new_start, new_stop = _translate_window(*counts)
    sample = assess_stop if not _is_plain_number(assess_stop) else lookback
    return (
        _restore_offset(new_lookback, sample),
        _restore_offset(new_start, sample),
        _restore_offset(new_stop, sample),
    )


def _offset_count(value) -> int:
    if isinstance(value, bool):
        raise _Unsplittable("window bound must be a real number")
    if isinstance(value, pd.Timedelta):
        return _timedelta_count(value)
    if isinstance(value, pd.DateOffset):
        return _date_offset_count(value)
    return int(_finite_number(value, "window"))


def _timedelta_count(value: pd.Timedelta) -> int:
    for unit in ("D", "h", "m", "s", "ms"):
        step = pd.Timedelta(np.timedelta64(1, unit))
        count = value / step
        if count == int(count):
            return int(count)
    raise _Unsplittable("lookback and assessment offsets must be whole time units")


def _date_offset_count(value: pd.DateOffset) -> int:
    pieces = []
    for key in ("years", "months", "weeks", "days", "hours", "minutes", "seconds"):
        amount = getattr(value, key, None) or 0
        if int(amount):
            pieces.append(int(amount))
    if len(pieces) != 1:
        raise _Unsplittable("a DateOffset window bound must use one calendar unit")
    return pieces[0]


def _restore_offset(count: int, sample):
    if _is_plain_number(sample):
        return int(count)
    if isinstance(sample, pd.Timedelta):
        if count == 0:
            return 0
        for unit in ("D", "h", "m", "s", "ms"):
            step = pd.Timedelta(np.timedelta64(1, unit))
            if sample / step == int(sample / step):
                return count * step
        raise _Unsplittable("cannot restore a translated timedelta window")
    if isinstance(sample, pd.DateOffset):
        for key in ("years", "months", "weeks", "days", "hours", "minutes", "seconds"):
            amount = getattr(sample, key, None) or 0
            if int(amount):
                return pd.DateOffset(**{key: int(count)})
    raise _Unsplittable("cannot restore a translated window")


def _is_plain_number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _random_prop(args: dict, kind: str) -> float:
    prop = args.get("prop")
    if prop is None:
        v = args.get("v")
        if v is None:
            if kind == "val_split":
                raise ValueError("validation splits require split_args['prop'].")
            raise ValueError("split_args need 'prop' or 'v'.")
        prop = 1.0 - 1.0 / float(v)
    elif not isinstance(prop, (float, int, np.floating, np.integer)) or isinstance(prop, bool):
        prop = _ratio_prop(prop)
    prop = float(prop)
    if not (0.0 < prop < 1.0):
        raise ValueError(f"prop must be in (0, 1), got {prop}.")
    return prop


def _ratio_prop(prop) -> float:
    """Length-2 ``(train, validation)`` becomes the training share of those two."""
    if isinstance(prop, (float, int, np.floating, np.integer)) and not isinstance(prop, bool):
        return float(prop)
    values = [float(part) for part in prop]
    if len(values) == 2:
        total = values[0] + values[1]
        if total <= 0:
            raise ValueError("prop proportions must sum to a positive number.")
        return values[0] / total
    if len(values) == 1:
        return values[0]
    raise ValueError(
        "prop must be a single proportion or a length-2 (training, validation) sequence."
    )


def _mc_positions(n: int, prop: float, rng: np.random.Generator, labels):
    if labels is None:
        n_in = int(np.floor(n * prop))
        if n_in < 1 or n_in >= n:
            raise _Unsplittable("Monte Carlo cut has an empty side")
        chosen = np.sort(rng.choice(n, size=n_in, replace=False).astype(int, copy=False))
        rest = np.setdiff1d(np.arange(n, dtype=int), chosen)
        return chosen, rest
    labels = np.asarray(labels)
    in_parts = []
    out_parts = []
    for value in pd.unique(labels):
        members = np.flatnonzero(labels == value)
        n_in = int(np.floor(len(members) * prop))
        if n_in >= len(members):
            n_in = len(members) - 1
        if n_in < 1:
            out_parts.append(members.astype(int, copy=False))
            continue
        picked = rng.choice(members, size=n_in, replace=False)
        in_parts.append(np.sort(picked.astype(int, copy=False)))
        out_parts.append(np.setdiff1d(members, picked))
    if not in_parts or not any(len(part) for part in out_parts):
        raise _Unsplittable("stratified Monte Carlo cut has an empty side")
    return np.sort(np.concatenate(in_parts)), np.sort(np.concatenate(out_parts))


def _group_positions(frame, group_col: str, prop, rng: np.random.Generator):
    if group_col not in frame.columns:
        raise ValueError(f"Group column {group_col!r} is not in the analysis set.")
    labels = frame[group_col].to_numpy()
    groups = pd.unique(labels)
    if len(groups) < 2:
        raise _Unsplittable("fewer than 2 groups")
    target = int(np.floor(len(frame) * float(prop)))
    if target < 1:
        raise _Unsplittable("group cut floors to an empty analysis set")
    order = rng.permutation(len(groups))
    chosen = []
    count = 0
    for index in order:
        group = groups[index]
        size = int(np.sum(np.array([_same(value, group) for value in labels])))
        if count > 0 and count + size >= len(frame):
            continue
        chosen.append(group)
        count += size
        if count >= target:
            break
    if count == 0 or count >= len(frame):
        raise _Unsplittable("group cut has an empty side")
    chosen_set = set(_hashable(value) for value in chosen)
    mask = np.array([_hashable(value) in chosen_set for value in labels], dtype=bool)
    inn = np.flatnonzero(mask)
    out = np.flatnonzero(~mask)
    if len(inn) == 0 or len(out) == 0:
        raise _Unsplittable("group cut has an empty side")
    return inn, out


def _maybe_labels(frame: pd.DataFrame, args: dict):
    strata = args.get("strata")
    if not strata:
        return None
    breaks = int(args.get("breaks", 4))
    pool = float(args.get("pool", 0.1))
    return _strata_labels(frame, strata, breaks, pool).to_numpy()


def _guard(frame: pd.DataFrame, classes, builder):
    try:
        return builder()
    except _Unsplittable:
        warnings.warn(_CANNOT, UserWarning, stacklevel=2)
        return _mock(frame, classes)


def _mock(frame: pd.DataFrame, classes) -> InternalCalibrationSplit:
    data = frame.reset_index(drop=True)
    inner = Split(
        data=data,
        in_id=np.arange(len(data), dtype=int),
        out_id=np.array([], dtype=int),
        id="Split1",
    )
    return InternalCalibrationSplit(inner, classes=classes, extra_class=classes[0])


def _from_positions(frame, inn, out, classes) -> InternalCalibrationSplit:
    built = make_splits(
        {
            "analysis": np.asarray(inn, dtype=int).tolist(),
            "assessment": np.asarray(out, dtype=int).tolist(),
        },
        data=frame.reset_index(drop=True),
        split_class=classes[0],
    )
    return InternalCalibrationSplit(built.split, classes=classes, extra_class=classes[0])


def _merged_args(x: RSplit, split_args) -> dict:
    merged = dict(x.split_args) if x.split_args else {}
    if split_args:
        merged.update(_require_mapping(split_args))
    return merged


def _kind_of(x: RSplit, args: dict) -> Optional[str]:
    kind = args.get("kind") or x.rsplit_class
    if kind:
        return str(kind)
    extra = x.extra_class
    if extra in _CLASSES:
        return extra
    return None


def _rng(args: dict, seed) -> np.random.Generator:
    if seed is None and "seed" in args:
        seed = args["seed"]
    return np.random.default_rng(None if seed is None else int(seed))


def _require_mapping(split_args) -> dict:
    if isinstance(split_args, dict):
        return dict(split_args)
    items = getattr(split_args, "items", None)
    if callable(items):
        return dict(items())
    raise TypeError("split_args must be a mapping of resample arguments.")


def _finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise _Unsplittable(f"{name} must be a real number to translate the window")
    number = float(value)
    if not math.isfinite(number):
        raise _Unsplittable(f"{name} must be finite")
    return number


def _hashable(value) -> object:
    if isinstance(value, np.generic):
        return value.item()
    return value


def _same(left, right) -> bool:
    return bool(_hashable(left) == _hashable(right))
