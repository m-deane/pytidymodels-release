"""Three-way train/validation/test splits and the validation rset.

Mirrors rsample ``initial_validation_split()``, ``initial_validation_time_split()``,
and ``validation_set()``.

``prop`` is a length-2 sequence ``(train, validation)`` of proportions of the
full data. Both elements lie in ``(0, 1)`` and their sum lies in ``(0, 1)``.
The test set is the remainder. Row counts use the same floors as rsample:
``n_train = floor(n * prop[0])`` and
``n_val = floor((n - n_train) * prop[1] / (1 - prop[0]))``.

On the three-way object the roles are ``training`` / ``validation`` /
``testing``. ``analysis()`` and ``assessment()`` raise, as in R.
``validation_set`` builds a one-split rset for ``fit_resamples`` / tune:
its data is the training rows stacked on the validation rows (the test rows
are omitted). Analysis is training and assessment is validation. This
library's ``testing()`` accessor is the assessment set, so on that split
``testing()`` returns the validation rows rather than the held-out test.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from py_rsample.split import RSplit, Split


@dataclass(eq=False)
class InitialValidationSplit:
    """Random or ordered train / validation / test split.

    Attributes:
        data: Source frame. Row positions are ``iloc`` positions into this frame.
        train_id: Positional indices of the training rows (sorted).
        val_id: Positional indices of the validation rows (sorted).
        test_id: Positional indices of the test rows (sorted).
        prop: ``(training proportion, validation proportion)`` of the full data.
        strata: Column used for stratified sampling, or None.
        breaks: Quantile breaks used when a numeric strata column is binned.
        pool: Strata smaller than this fraction of rows are pooled into the largest.
        time_ordered: True when rows were assigned in order (training, then
            validation, then test) rather than at random.
        id: Split identifier.
    """

    data: pd.DataFrame
    train_id: np.ndarray
    val_id: np.ndarray
    test_id: np.ndarray
    prop: Tuple[float, float]
    strata: Optional[str] = None
    breaks: int = 4
    pool: float = 0.1
    time_ordered: bool = False
    id: str = "split"

    def training(self) -> pd.DataFrame:
        """Training rows, in ascending original position."""
        return self._slice(self.train_id)

    def validation(self) -> pd.DataFrame:
        """Validation rows, in ascending original position."""
        return self._slice(self.val_id)

    def testing(self) -> pd.DataFrame:
        """Held-out test rows, in ascending original position."""
        return self._slice(self.test_id)

    def analysis(self) -> pd.DataFrame:
        """Not defined on a three-way split (rsample raises here too)."""
        raise ValueError(
            "The initial validation split does not contain an analysis set. "
            "You can access the training data with training()."
        )

    def assessment(self) -> pd.DataFrame:
        """Not defined on a three-way split (rsample raises here too)."""
        raise ValueError(
            "The initial validation split does not contain an assessment set. "
            "You can access the testing data with testing()."
        )

    def _slice(self, indices: np.ndarray) -> pd.DataFrame:
        return self.data.iloc[indices].reset_index(drop=True)

    def __repr__(self) -> str:
        name = "InitialValidationTimeSplit" if self.time_ordered else "InitialValidationSplit"
        return (
            f"{name}(<{len(self.train_id)}/{len(self.val_id)}/{len(self.test_id)}/"
            f"{len(self.data)}>)"
        )


class ValSplit(RSplit):
    """Analysis/assessment split produced by ``validation_set``.

    ``training()`` / ``analysis()`` return the training rows.
    ``testing()`` / ``assessment()`` / ``validation()`` return the validation
    rows. The original three-way test set is not stored here. ``testing()``
    follows the library-wide assessment accessor that ``fit_resamples`` calls.
    """

    def validation(self) -> pd.DataFrame:
        """Validation rows (the assessment set of this split)."""
        return self.assessment()

    def __repr__(self) -> str:
        return (
            f"ValSplit(id={self._split.id}, train={len(self._split.in_id)}, "
            f"validation={len(self._split.out_id)})"
        )


@dataclass(eq=False)
class ValidationSet:
    """One-split rset whose assessment set is the validation data.

    Iterable of :class:`ValSplit`. Pass it to ``fit_resamples`` or the tune
    functions the same way as ``vfold_cv``.
    """

    splits: list
    id: str = "validation"
    prop: Tuple[float, float] = (0.6, 0.2)
    strata: Optional[str] = None
    time_ordered: bool = False

    def __iter__(self):
        return iter(self.splits)

    def __len__(self) -> int:
        return len(self.splits)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return ValidationSet(
                splits=self.splits[idx],
                id=self.id,
                prop=self.prop,
                strata=self.strata,
                time_ordered=self.time_ordered,
            )
        return self.splits[idx]

    def __repr__(self) -> str:
        kind = "time" if self.time_ordered else "random"
        if not self.splits:
            return f"ValidationSet(id={self.id!r}, kind={kind}, splits=0)"
        split = self.splits[0]
        return (
            f"ValidationSet(id={self.id!r}, kind={kind}, "
            f"train={len(split.split.in_id)}, validation={len(split.split.out_id)})"
        )


def initial_validation_split(
    data: pd.DataFrame,
    prop: Sequence[float] = (0.6, 0.2),
    strata: Optional[str] = None,
    breaks: int = 4,
    pool: float = 0.1,
    seed: Optional[int] = None,
) -> InitialValidationSplit:
    """Random three-way split into training, validation, and test.

    ``prop[0]`` is the share of rows assigned to training and ``prop[1]`` the
    share assigned to validation. The rest are the test set. Sampling is
    without replacement. With ``strata``, each stratum (quantile bins, for a
    numeric column with more than five distinct values) is divided with the
    same floors, after strata smaller than ``pool`` are merged into the largest
    stratum.

    ``seed`` is the Python stand-in for calling R's ``set.seed`` before
    ``initial_validation_split``. ``None`` draws from a fresh generator.

    Args:
        data: Frame to split. Positions are row order, not index labels.
        prop: Length-2 proportions ``(training, validation)`` of the full data.
        strata: Optional column name for stratified sampling.
        breaks: Quantile count when binning a numeric strata column.
        pool: Merge strata whose share of rows is below this fraction.
        seed: Random seed. Omit for a non-deterministic split.

    Returns:
        :class:`InitialValidationSplit`. Use ``training()``, ``validation()``,
        and ``testing()``. Pass the result to ``validation_set()`` to tune.
    """
    frame = _require_frame(data)
    proportions = _check_prop_3(prop)
    labels = None
    if strata is not None:
        labels = _strata_labels(frame, strata, breaks, pool)
    rng = np.random.default_rng(seed)
    train_id, val_id, test_id = _three_way_ids(len(frame), proportions, rng, labels)
    _reject_empty_training(train_id, val_id, test_id)
    _warn_empty_holdout(train_id, val_id, test_id)
    return InitialValidationSplit(
        data=frame,
        train_id=train_id,
        val_id=val_id,
        test_id=test_id,
        prop=proportions,
        strata=strata,
        breaks=int(breaks),
        pool=float(pool),
        time_ordered=False,
    )


def initial_validation_time_split(
    data: pd.DataFrame,
    prop: Sequence[float] = (0.6, 0.2),
    date_column: Optional[str] = None,
) -> InitialValidationSplit:
    """Ordered three-way split: earliest rows train, then validation, then test.

    Matches ``rsample::initial_validation_time_split``: assignment follows
    current row order. It does not sort the frame. Pass ``date_column`` to
    reject a column that is not already ascending (the same guard as
    ``initial_time_split``).

    Args:
        data: Frame already in chronological order.
        prop: Length-2 proportions ``(training, validation)`` of the full data.
        date_column: Optional date column that must be non-decreasing.

    Returns:
        :class:`InitialValidationSplit` with ``time_ordered=True``.
    """
    frame = _require_frame(data)
    proportions = _check_prop_3(prop)
    _check_sorted_dates(frame, date_column)
    n_train, n_val, _n_test = _role_counts(len(frame), proportions)
    train_id = np.arange(0, n_train, dtype=int)
    val_id = np.arange(n_train, n_train + n_val, dtype=int)
    test_id = np.arange(n_train + n_val, len(frame), dtype=int)
    _reject_empty_training(train_id, val_id, test_id)
    _warn_empty_holdout(train_id, val_id, test_id)
    return InitialValidationSplit(
        data=frame,
        train_id=train_id,
        val_id=val_id,
        test_id=test_id,
        prop=proportions,
        strata=None,
        time_ordered=True,
    )


def validation_set(split: InitialValidationSplit) -> ValidationSet:
    """Build the one-split rset used to tune on the validation rows.

    The rset's data is training rows stacked on validation rows (the test rows
    are left behind, as in ``rsample::validation_set``). ``training()`` on the
    split returns the training rows and ``testing()`` / ``validation()`` return
    the validation rows, which is the analysis/assessment contract
    ``fit_resamples`` and ``tune_grid`` already use.

    Args:
        split: Result of ``initial_validation_split`` or
            ``initial_validation_time_split``.

    Returns:
        :class:`ValidationSet` of length 1.
    """
    if not isinstance(split, InitialValidationSplit):
        raise TypeError(
            "split must be an InitialValidationSplit from initial_validation_split() "
            "or initial_validation_time_split()."
        )
    train = split.training()
    held = split.validation()
    combined = pd.concat([train, held], ignore_index=True)
    n_train = len(train)
    inner = Split(
        data=combined,
        in_id=np.arange(n_train, dtype=int),
        out_id=np.arange(n_train, n_train + len(held), dtype=int),
        id="validation",
    )
    kind = "time_val_split" if split.time_ordered else "val_split"
    return ValidationSet(
        splits=[
            ValSplit(
                inner,
                rsplit_class=kind,
                split_args={
                    "kind": kind,
                    "prop": split.prop,
                    "strata": split.strata,
                    "breaks": split.breaks,
                    "pool": split.pool,
                },
            )
        ],
        id="validation",
        prop=split.prop,
        strata=split.strata,
        time_ordered=split.time_ordered,
    )


def validation(split):
    """Extract the validation rows from a three-way split or a validation rset split."""
    method = getattr(split, "validation", None)
    if not callable(method):
        raise TypeError(f"No validation() method for objects of type {type(split).__name__}.")
    return method()


def _require_frame(data: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a DataFrame, got {type(data).__name__}.")
    if len(data) < 1:
        raise ValueError("data must contain at least one row.")
    return data


def _check_prop_3(prop: Sequence[float]) -> Tuple[float, float]:
    if isinstance(prop, (float, int, np.floating, np.integer)) and not isinstance(prop, bool):
        raise ValueError(
            "prop needs to contain the proportions for training and validation "
            "(a length-2 sequence). A single float is the two-way initial_split() proportion."
        )
    try:
        values = [float(part) for part in prop]
    except TypeError as exc:
        raise ValueError(
            "prop needs to contain the proportions for training and validation."
        ) from exc
    if len(values) != 2:
        raise ValueError(
            "prop needs to contain the proportions for training and validation "
            f"(length 2); got length {len(values)}."
        )
    if any(np.isnan(value) for value in values):
        raise ValueError("prop cannot contain NA.")
    if any(not (value > 0.0 and value < 1.0) for value in values):
        raise ValueError("Elements of prop need to be in (0, 1).")
    if not (0.0 < values[0] + values[1] < 1.0):
        raise ValueError("The sum of the proportions in prop needs to be in (0, 1).")
    return (values[0], values[1])


def _role_counts(n: int, prop: Tuple[float, float]) -> Tuple[int, int, int]:
    """rsample floors: train share of n, validation share of what remains."""
    n_train = int(np.floor(n * prop[0]))
    n_train = min(max(n_train, 0), n)
    n_holdout = n - n_train
    prop_val = prop[1] / (1.0 - prop[0])
    n_val = int(np.floor(n_holdout * prop_val))
    n_val = min(max(n_val, 0), n_holdout)
    return n_train, n_val, n_holdout - n_val


def _three_way_ids(
    n: int,
    prop: Tuple[float, float],
    rng: np.random.Generator,
    labels: Optional[pd.Series],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if labels is None:
        train, val, test = _allocate(np.arange(n), prop, rng)
    else:
        train_parts = []
        val_parts = []
        test_parts = []
        for value in pd.unique(labels):
            members = np.flatnonzero(labels.to_numpy() == value)
            part_train, part_val, part_test = _allocate(members, prop, rng)
            train_parts.append(part_train)
            val_parts.append(part_val)
            test_parts.append(part_test)
        train = _concat(train_parts)
        val = _concat(val_parts)
        test = _concat(test_parts)
    return np.sort(train), np.sort(val), np.sort(test)


def _allocate(
    indices: np.ndarray, prop: Tuple[float, float], rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = np.array(indices, dtype=int, copy=True)
    rng.shuffle(ordered)
    n_train, n_val, _n_test = _role_counts(len(ordered), prop)
    return (
        ordered[:n_train],
        ordered[n_train : n_train + n_val],
        ordered[n_train + n_val :],
    )


def _concat(parts: list) -> np.ndarray:
    if not parts:
        return np.array([], dtype=int)
    return np.concatenate(parts).astype(int, copy=False)


def _strata_labels(data: pd.DataFrame, strata: str, breaks: int, pool: float) -> pd.Series:
    if not isinstance(strata, str):
        raise TypeError(f"strata must be a column name, got {type(strata).__name__}.")
    if strata not in data.columns:
        raise ValueError(
            f"Strata column '{strata}' not found in data. Available: {list(data.columns)}"
        )
    if isinstance(breaks, bool) or not isinstance(breaks, (int, np.integer)) or int(breaks) < 2:
        raise ValueError(f"breaks must be an integer >= 2, got {breaks!r}.")
    pool_value = float(pool)
    if not (0.0 < pool_value < 1.0):
        raise ValueError(f"pool must be in (0, 1), got {pool!r}.")

    series = data[strata]
    if pd.api.types.is_numeric_dtype(series) and int(series.nunique(dropna=True)) > 5:
        try:
            binned = pd.qcut(series, q=int(breaks), duplicates="drop")
        except ValueError as exc:
            raise ValueError(
                f"Could not bin numeric strata '{strata}' into {breaks} quantile breaks."
            ) from exc
        labels = pd.Series(np.asarray(binned.astype(str)), index=np.arange(len(data)))
    else:
        labels = pd.Series(series.astype("object").to_numpy(), index=np.arange(len(data)))
        labels = labels.where(labels.notna(), other="__NA__")
    return _pool_labels(labels, pool_value)


def _pool_labels(labels: pd.Series, pool: float) -> pd.Series:
    labels = labels.astype("object")
    counts = labels.value_counts(dropna=False)
    small = counts[counts < pool * len(labels)]
    if small.empty or len(small) >= len(counts):
        return labels
    largest = counts.drop(index=small.index).idxmax()
    pooled = labels.copy()
    pooled[labels.isin(list(small.index))] = largest
    return pooled


def _check_sorted_dates(data: pd.DataFrame, date_column: Optional[str]) -> None:
    if date_column is None:
        return
    if date_column not in data.columns:
        raise ValueError(
            f"Date column '{date_column}' not found in data. Available: {list(data.columns)}"
        )
    values = data[date_column].to_numpy()
    if len(values) > 1 and not bool(np.all(values[:-1] <= values[1:])):
        raise ValueError(
            f"Date column '{date_column}' is not sorted in ascending order. "
            "initial_validation_time_split assigns the earliest rows to training. "
            f"Sort first with: data = data.sort_values('{date_column}').reset_index(drop=True)"
        )


def _reject_empty_training(train_id: np.ndarray, val_id: np.ndarray, test_id: np.ndarray) -> None:
    if len(train_id) < 1:
        raise ValueError(
            "Training set is empty. Raise prop[0] or add rows so floor(n * prop[0]) >= 1 "
            f"(validation={len(val_id)}, testing={len(test_id)})."
        )


def _warn_empty_holdout(train_id: np.ndarray, val_id: np.ndarray, test_id: np.ndarray) -> None:
    if len(val_id) == 0 or len(test_id) == 0:
        warnings.warn(
            "Initial validation split has an empty role "
            f"(training={len(train_id)}, validation={len(val_id)}, testing={len(test_id)}). "
            "The proportions floor to zero for this sample size.",
            UserWarning,
            stacklevel=3,
        )
