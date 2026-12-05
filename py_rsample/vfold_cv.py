"""
V-fold cross-validation for general data (not time series specific)

Provides standard k-fold cross-validation splits for model evaluation.
"""

from typing import Optional, List
import warnings
import pandas as pd
import numpy as np
from dataclasses import dataclass

from py_rsample.split import RSplit, Split
from py_rsample.validation_split import _strata_labels
from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)


@dataclass
class VFoldCV:
    """
    Container for V-fold cross-validation splits.

    Provides k-fold cross-validation where data is randomly partitioned into
    v groups (folds). Each fold serves as the assessment/test set once while
    the remaining folds form the analysis/training set.

    Attributes:
        splits: List of RSplit objects, one per fold
        v: Number of folds
        stratified: Whether stratification was used
        strata: Column name used for stratification (if any)
    """

    splits: List[RSplit]
    v: int
    stratified: bool = False
    strata: Optional[str] = None

    def __iter__(self):
        """Iterate over splits"""
        return iter(self.splits)

    def __len__(self):
        """Number of splits"""
        return len(self.splits)

    def __getitem__(self, idx):
        """Get split by index"""
        return self.splits[idx]


def vfold_cv(
    data: pd.DataFrame,
    v: int = 10,
    repeats: int = 1,
    strata: Optional[str] = None,
    seed: Optional[int] = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
    breaks: int = 4,
    pool: float = 0.1,
) -> VFoldCV:
    """
    Create V-fold cross-validation splits.

    Randomly splits data into v groups (folds) for cross-validation. Each fold
    serves as the test set once while the remaining folds form the training set.

    Args:
        data: DataFrame to split
        v: Number of folds (default: 10)
        repeats: Number of times to repeat the v-fold partitioning (default: 1)
        strata: Optional column name for stratified sampling. As in R's
            ``rsample::make_strata``, a numeric column with more than 5
            distinct values is binned into ``breaks`` quantile bins, and strata
            holding less than ``pool`` of the rows are pooled into the largest
            stratum. Missing strata values form their own stratum.
        seed: Random seed for reproducibility
        target: Optional target column name. If provided and drop_na_target=True,
            rows with NaN in this column are removed before creating folds.
        drop_na_target: If True (default), drop rows with NaN target. Set False to keep them.
        breaks: Number of quantile bins for a numeric ``strata`` column (default 4).
        pool: Strata smaller than this proportion of rows are pooled (default 0.1).

    Returns:
        VFoldCV object containing all splits

    Raises:
        ValueError: if a stratified assignment would leave a fold empty.

    Examples:
        >>> # Basic 5-fold CV
        >>> folds = vfold_cv(data, v=5)
        >>>
        >>> # 10-fold CV with stratification
        >>> folds = vfold_cv(data, v=10, strata='outcome')
        >>>
        >>> # Repeated CV
        >>> folds = vfold_cv(data, v=5, repeats=3)
        >>>
        >>> # Iterate over folds
        >>> for fold in folds:
        ...     train = fold.training()
        ...     test = fold.testing()
    """
    if v < 2:
        raise ValueError("v must be at least 2")

    # Filter NaN target rows if target column is specified
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=2)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=2)

    # Use local RNG to avoid polluting global state
    rng = np.random.default_rng(seed)

    n = len(data)
    if v > n:
        raise ValueError(f"v={v} exceeds number of rows ({n}). Use v <= {n}.")
    splits = []

    # Warn about imbalanced strata
    strata_labels = None
    if strata is not None:
        if strata not in data.columns:
            raise ValueError(f"Strata column '{strata}' not found in data")
        strata_labels = _strata_labels(data, strata, breaks, pool)
        strata_counts = strata_labels.value_counts()
        small_strata = strata_counts[strata_counts < v]
        if len(small_strata) > 0:
            warnings.warn(
                f"Some strata have fewer samples than v={v} folds. "
                f"Strata with insufficient samples: "
                f"{dict(small_strata)}. "
                f"These strata will not be represented in all folds, "
                f"which may lead to unreliable cross-validation estimates.",
                UserWarning,
                stacklevel=2,
            )

    for repeat in range(repeats):
        if strata is not None:
            # Stratified sampling
            fold_assignments = _stratified_fold_assignment(
                data, strata, v, rng, labels=strata_labels
            )
        else:
            # Random assignment to folds
            indices = np.arange(n)
            rng.shuffle(indices)
            fold_assignments = np.array_split(indices, v)

        # Create RSplit for each fold
        for fold_idx in range(v):
            # Test set is the current fold
            if strata is not None:
                test_indices = fold_assignments[fold_idx]
            else:
                test_indices = fold_assignments[fold_idx]

            # Train set is all other folds
            if strata is not None:
                train_indices = np.concatenate(
                    [fold_assignments[i] for i in range(v) if i != fold_idx]
                )
            else:
                train_indices = np.concatenate(
                    [fold_assignments[i] for i in range(v) if i != fold_idx]
                )

            # Create Split and wrap in RSplit
            split_id = (
                f"Fold{fold_idx+1:02d}"
                if repeats == 1
                else f"Repeat{repeat+1}_Fold{fold_idx+1:02d}"
            )
            split_obj = Split(data=data, in_id=train_indices, out_id=test_indices, id=split_id)
            rsplit = RSplit(
                split_obj,
                rsplit_class="vfold_split",
                split_args={
                    "v": v,
                    "repeats": repeats,
                    "strata": strata,
                    "breaks": breaks,
                    "pool": pool,
                },
            )
            splits.append(rsplit)

    return VFoldCV(splits=splits, v=v, stratified=strata is not None, strata=strata)


def group_vfold_cv(
    data: pd.DataFrame,
    group_col: str,
    v: int = 5,
    seed: Optional[int] = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> VFoldCV:
    """
    Create group-aware V-fold cross-validation splits.

    Ensures all observations from a group appear in the same fold.
    Uses sklearn's GroupKFold under the hood.

    Args:
        data: DataFrame to split
        group_col: Column defining group membership
        v: Number of folds (default: 5)
        seed: Random seed for reproducibility (controls group-to-fold assignment)
        target: Optional target column name for NaN filtering
        drop_na_target: If True (default), drop rows with NaN target

    Returns:
        VFoldCV object containing group-aware splits

    Examples:
        >>> folds = group_vfold_cv(data, group_col="subject_id", v=5)
        >>> for fold in folds:
        ...     train = fold.training()
        ...     test = fold.testing()
    """
    if v < 2:
        raise ValueError("v must be at least 2")

    if group_col not in data.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    # Filter NaN target rows if target column is specified
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=2)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=2)

    n_groups = data[group_col].nunique()
    if v > n_groups:
        raise ValueError(
            f"v={v} exceeds number of unique groups ({n_groups}). " f"Use v <= {n_groups}."
        )

    # Shuffle groups with seed for reproducibility, then assign to folds
    rng = np.random.default_rng(seed)
    unique_groups = data[group_col].unique()
    shuffled_indices = rng.permutation(len(unique_groups))
    shuffled_groups = unique_groups[shuffled_indices]

    # Assign groups to folds (round-robin)
    group_to_fold = {}
    for i, group in enumerate(shuffled_groups):
        group_to_fold[group] = i % v

    groups = data[group_col].values
    fold_labels = np.array([group_to_fold[g] for g in groups])

    splits = []
    for fold_idx in range(v):
        test_mask = fold_labels == fold_idx
        train_indices = np.where(~test_mask)[0]
        test_indices = np.where(test_mask)[0]

        split_obj = Split(
            data=data,
            in_id=train_indices,
            out_id=test_indices,
            id=f"Fold{fold_idx + 1:02d}",
        )
        splits.append(
            RSplit(
                split_obj,
                rsplit_class="group_vfold_split",
                split_args={"v": v, "group": group_col, "balance": None},
            )
        )

    return VFoldCV(
        splits=splits,
        v=v,
        stratified=False,
        strata=None,
    )


def _stratified_fold_assignment(
    data: pd.DataFrame,
    strata_col: str,
    v: int,
    rng: np.random.Generator = None,
    labels: Optional[pd.Series] = None,
) -> List[np.ndarray]:
    """
    Create stratified fold assignments.

    Ensures each fold has approximately the same distribution of the strata variable.

    Args:
        data: DataFrame
        strata_col: Column name to stratify by
        v: Number of folds
        rng: Local random number generator instance
        labels: Optional precomputed stratum label per row (positional); when
            omitted the raw column values are used, with missing values as
            their own stratum.

    Returns:
        List of arrays, one per fold, containing row indices
    """
    if strata_col not in data.columns:
        raise ValueError(f"Strata column '{strata_col}' not found in data")

    if rng is None:
        rng = np.random.default_rng()

    # Get stratification variable (binned/pooled labels when supplied)
    if labels is None:
        raw = pd.Series(data[strata_col].astype("object").to_numpy())
        labels = raw.where(raw.notna(), other="__NA__")
    strata = pd.Series(np.asarray(labels, dtype=object))

    # Initialize fold assignments
    fold_lists = [[] for _ in range(v)]

    # For each stratum, assign indices to folds.
    # NOTE: these must be POSITIONAL indices (0..n-1), not pandas index labels,
    # because RSplit.training()/.testing() consume in_id/out_id via .iloc.
    # Using .index.tolist() (labels) would break on any non-RangeIndex frame
    # (datetime index, filtered/shuffled rows) — IndexError or silently wrong
    # rows. This mirrors the safe np.where(...) pattern in group_vfold_cv.
    strata_values = strata.values
    # Round-robin continues across strata: each stratum starts at the fold
    # after the one the previous stratum ended on. Restarting at fold 0 for
    # every stratum left later folds empty whenever strata were smaller than v
    # (e.g. 100 continuous values, v=5 -> test sizes [100, 0, 0, 0, 0]).
    offset = 0
    for stratum_value in strata.unique():
        # Get positional indices for this stratum
        stratum_indices = np.where(strata_values == stratum_value)[0]

        # Shuffle within stratum
        rng.shuffle(stratum_indices)

        for i, idx in enumerate(stratum_indices):
            fold_lists[(offset + i) % v].append(idx)
        offset = (offset + len(stratum_indices)) % v

    empty = [i + 1 for i, fold_list in enumerate(fold_lists) if not fold_list]
    if empty:
        raise ValueError(
            f"Stratified v-fold CV on '{strata_col}' would leave fold(s) {empty} empty "
            f"({len(strata_values)} rows, v={v}). Use fewer folds or coarser strata."
        )

    # Convert to arrays and shuffle each fold
    fold_arrays = []
    for fold_list in fold_lists:
        fold_array = np.array(fold_list)
        rng.shuffle(fold_array)
        fold_arrays.append(fold_array)

    return fold_arrays
