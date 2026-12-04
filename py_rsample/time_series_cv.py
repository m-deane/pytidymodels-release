"""
Time series cross-validation with rolling and expanding windows

Provides time_series_cv() for creating multiple train/test folds for time series validation.
Also provides time_series_nested_cv() for group-aware CV splits.
"""

from typing import Union, Optional, List, Dict
import copy
import logging
import warnings
import pandas as pd
import numpy as np

from py_rsample.split import Split, RSplit
from py_rsample.period_parser import parse_period
from py_rsample.initial_split import (
    _DROP_NA_UNSET,
    _filter_nan_target,
    _resolve_drop_na_target,
)

# L-F1 fix: use a module-level logger instead of print() so that nested/global
# CV helpers don't spam notebook outputs or CI logs.
_LOGGER = logging.getLogger(__name__)


class TimeSeriesCV:
    """
    Time series cross-validation with rolling or expanding windows.

    Creates multiple chronological train/test splits for time series validation.
    Supports both rolling window (fixed training size) and expanding window
    (growing training size).

    Attributes:
        data: Original DataFrame
        date_column: Name of date column
        initial: Initial training period size
        assess: Assessment (test) period size
        skip: Gap between consecutive folds
        cumulative: If True, use expanding window; if False, use rolling window
        lag: Gap between train and test (forecast horizon)
        splits: List of RSplit objects

    Example:
        >>> cv = TimeSeriesCV(
        ...     data=sales_data,
        ...     date_column="date",
        ...     initial="2 years",
        ...     assess="3 months",
        ...     skip=0,
        ...     cumulative=True,  # Expanding window
        ...     lag="1 month"
        ... )
        >>> for split in cv:
        ...     train = split.training()
        ...     test = split.testing()
    """

    def __init__(
        self,
        data: pd.DataFrame,
        date_column: str,
        initial: Union[str, int, pd.Timedelta],
        assess: Union[str, int, pd.Timedelta],
        skip: Union[str, int, pd.Timedelta] = 0,
        cumulative: bool = True,
        lag: Union[str, int, pd.Timedelta] = 0,
        slice_limit: int = None,
        target: Optional[str] = None,
        drop_na_target: bool = _DROP_NA_UNSET,
    ):
        """
        Initialize time series cross-validation.

        Args:
            data: DataFrame with time series data
            date_column: Name of date column
            initial: Initial training period size
                - int: Number of rows
                - str: Period like "2 years"
                - Timedelta: pandas Timedelta
            assess: Assessment (test) period size
            skip: Gap between consecutive folds (default 0 = no gap)
            cumulative: If True, use expanding window; if False, use rolling window
            lag: Gap between train and test (forecast horizon)
            slice_limit: Maximum number of folds to create (default None = all folds)
            target: Optional target column name. If provided and drop_na_target=True,
                rows with NaN in this column are removed before creating splits.
            drop_na_target: If True (default), drop rows with NaN target. Set False to keep them.

        Raises:
            ValueError: If parameters are invalid
        """
        # Filter NaN target rows if target column is specified
        drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=3)
        if target is not None and drop_na_flag:
            data = _filter_nan_target(data, target, drop_na_flag, stacklevel=3)

        self.data = data
        self.date_column = date_column
        self.cumulative = cumulative
        self.slice_limit = slice_limit

        # Validate date column
        if date_column not in data.columns:
            raise ValueError(
                f"Date column '{date_column}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
            raise ValueError(
                f"Column '{date_column}' must be datetime type, got {data[date_column].dtype}"
            )

        # Validate date column is sorted in ascending order
        date_values = data[date_column].values
        if len(date_values) > 1 and not np.all(date_values[:-1] <= date_values[1:]):
            raise ValueError(
                f"Date column '{date_column}' is not sorted in ascending order. "
                f"Time series cross-validation requires chronologically ordered data. "
                f"Sort your data first with: data = data.sort_values('{date_column}').reset_index(drop=True)"
            )

        # Parse periods to row counts
        self.initial = parse_period(initial, data, date_column)
        self.assess = parse_period(assess, data, date_column)
        self.skip = parse_period(skip, data, date_column)
        self.lag = parse_period(lag, data, date_column)

        # Validate parameters
        if self.initial < 1:
            raise ValueError(f"initial must be at least 1, got {self.initial}")
        if self.assess < 1:
            raise ValueError(f"assess must be at least 1, got {self.assess}")
        if self.skip < 0:
            raise ValueError(f"skip must be non-negative, got {self.skip}")
        if self.lag < 0:
            raise ValueError(f"lag must be non-negative, got {self.lag}")

        # Create splits
        self.splits = self._create_splits()

    def _create_splits(self) -> List[RSplit]:
        """
        Create all train/test splits.

        Returns:
            List of RSplit objects
        """
        n = len(self.data)
        splits = []
        split_args = {
            "kind": "time_series_split",
            "initial": self.initial,
            "assess": self.assess,
            "skip": self.skip,
            "lag": self.lag,
            "cumulative": self.cumulative,
        }

        # Starting position for first training set (always 0)
        # Ending position for first training set
        train_end = self.initial

        # Counter for split IDs
        fold_num = 1

        while True:
            # Calculate test start and end
            test_start = train_end + self.lag
            test_end = test_start + self.assess

            # Check if we have enough data for the test set
            if test_end > n:
                break

            # Create indices
            if self.cumulative:
                # Expanding window: training set grows from 0 to train_end
                train_indices = np.arange(0, train_end)
            else:
                # Rolling window: fixed-size training set
                train_indices = np.arange(train_end - self.initial, train_end)

            test_indices = np.arange(test_start, test_end)

            # Create split
            split = Split(
                data=self.data, in_id=train_indices, out_id=test_indices, id=f"Slice{fold_num:03d}"
            )

            splits.append(
                RSplit(split, rsplit_class="time_series_split", split_args=dict(split_args))
            )

            # Move to next fold
            # skip + assess moves us to the next assessment period
            train_end += self.skip + self.assess
            fold_num += 1

        if len(splits) == 0:
            raise ValueError(
                f"Not enough data to create any splits. "
                f"Need at least {self.initial + self.lag + self.assess} rows, "
                f"have {n} rows"
            )

        # Limit number of splits if requested
        if self.slice_limit is not None:
            splits = splits[: self.slice_limit]

        return splits

    def __iter__(self):
        """Iterate over splits"""
        return iter(self.splits)

    def __len__(self):
        """Number of splits"""
        return len(self.splits)

    def __getitem__(self, index):
        """Get split by index"""
        return self.splits[index]

    def __repr__(self):
        """String representation"""
        window_type = "expanding" if self.cumulative else "rolling"
        return (
            f"TimeSeriesCV({window_type} window, {len(self.splits)} splits, "
            f"initial={self.initial}, assess={self.assess}, lag={self.lag})"
        )


def time_series_cv(
    data: pd.DataFrame,
    date_column: str,
    initial: Union[str, int, pd.Timedelta],
    assess: Union[str, int, pd.Timedelta],
    skip: Union[str, int, pd.Timedelta] = 0,
    cumulative: bool = True,
    lag: Union[str, int, pd.Timedelta] = 0,
    slice_limit: int = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> TimeSeriesCV:
    """
    Create time series cross-validation splits.

    Creates multiple chronological train/test splits for time series validation.
    Supports both rolling window (fixed training size) and expanding window
    (growing training size).

    Args:
        data: DataFrame with time series data
        date_column: Name of date column
        initial: Initial training period size
            - int: Number of rows
            - str: Period like "2 years", "6 months"
            - Timedelta: pandas Timedelta
        assess: Assessment (test) period size
        skip: Gap between consecutive folds (default 0)
        cumulative: If True, use expanding window; if False, use rolling window
        lag: Gap between train and test (forecast horizon)
        slice_limit: Maximum number of folds to create (default None = all folds)
        target: Optional target column name. If provided and drop_na_target=True,
            rows with NaN in this column are removed before creating splits.
        drop_na_target: If True (default), drop rows with NaN target. Set False to keep them.

    Returns:
        TimeSeriesCV object (iterable of RSplit objects)

    Examples:
        >>> # Expanding window: 2-year initial, 3-month assessment
        >>> cv = time_series_cv(
        ...     data=sales_data,
        ...     date_column="date",
        ...     initial="2 years",
        ...     assess="3 months",
        ...     cumulative=True
        ... )
        >>> for split in cv:
        ...     train = split.training()
        ...     test = split.testing()

        >>> # Rolling window with 1-month lag
        >>> cv = time_series_cv(
        ...     data=sales_data,
        ...     date_column="date",
        ...     initial="1 year",
        ...     assess="1 month",
        ...     cumulative=False,  # Rolling window
        ...     lag="1 month"
        ... )

        >>> # Integer-based (row counts)
        >>> cv = time_series_cv(
        ...     data=sales_data,
        ...     date_column="date",
        ...     initial=100,  # 100 rows
        ...     assess=20,    # 20 rows
        ...     skip=10       # Skip 10 rows between folds
        ... )
    """
    return TimeSeriesCV(
        data=data,
        date_column=date_column,
        initial=initial,
        assess=assess,
        skip=skip,
        cumulative=cumulative,
        lag=lag,
        slice_limit=slice_limit,
        target=target,
        drop_na_target=drop_na_target,
    )


def time_series_nested_cv(
    data: pd.DataFrame,
    group_col: str,
    date_column: str,
    initial: Union[str, int, pd.Timedelta],
    assess: Union[str, int, pd.Timedelta],
    skip: Union[str, int, pd.Timedelta] = 0,
    cumulative: bool = True,
    lag: Union[str, int, pd.Timedelta] = 0,
    slice_limit: int = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> Dict[str, TimeSeriesCV]:
    """
    Create time series cross-validation splits per group (group-aware CV).

    This is per-group single-level CV, not nested CV: each group gets one
    level of splits. For outer x inner nested cross-validation use
    :func:`py_rsample.nested_resamples`.

    This is a convenience function that creates separate time series CV splits
    for each unique value in the group column. Each group gets its own CV splits
    based on that group's data. Designed to work seamlessly with
    WorkflowSet.fit_nested_resamples().

    Args:
        data: DataFrame with time series data
        group_col: Column name identifying groups (e.g., 'country', 'store_id')
        date_column: Name of date column
        initial: Initial training period size
            - int: Number of rows
            - str: Period like "2 years", "6 months"
            - Timedelta: pandas Timedelta
        assess: Assessment (test) period size
        skip: Gap between consecutive folds (default 0)
        cumulative: If True, use expanding window; if False, use rolling window
        lag: Gap between train and test (forecast horizon)
        slice_limit: Maximum number of folds per group (default None = all folds)
        target: Optional target column name. If provided and drop_na_target=True,
            rows with NaN in this column are removed per group before creating splits.
        drop_na_target: If True (default), drop rows with NaN target. Set False to keep them.

    Returns:
        Dictionary mapping group names to TimeSeriesCV objects
        Example: {'USA': TimeSeriesCV(...), 'Germany': TimeSeriesCV(...), ...}

    Examples:
        >>> # Create CV splits per country (nested modeling)
        >>> cv_by_country = time_series_nested_cv(
        ...     data=sales_data,
        ...     group_col='country',
        ...     date_column='date',
        ...     initial='18 months',
        ...     assess='3 months',
        ...     skip='2 months',
        ...     cumulative=False
        ... )
        >>>
        >>> # Use with WorkflowSet.fit_nested_resamples()
        >>> from py_workflowsets import WorkflowSet
        >>> from py_yardstick import metric_set, rmse, mae
        >>>
        >>> wf_set = WorkflowSet.from_cross(
        ...     preproc=["sales ~ price", "sales ~ price + promotion"],
        ...     models=[linear_reg()]
        ... )
        >>>
        >>> results = wf_set.fit_nested_resamples(
        ...     resamples=cv_by_country,
        ...     group_col='country',
        ...     metrics=metric_set(rmse, mae)
        ... )

    Notes:
        - Each group gets its own independent CV splits based on that group's data
        - Periods (initial, assess, skip, lag) are parsed relative to each group's date range
        - Groups with insufficient data will raise ValueError from TimeSeriesCV
        - Use this for per-group modeling (fit_nested_resamples)
        - For global modeling, use time_series_global_cv() instead
    """
    # Validate group column
    if group_col not in data.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    # Resolve once (warns once) rather than once per group.
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=2)

    # Get unique groups
    groups = data[group_col].unique()

    # Create CV splits per group
    cv_by_group = {}
    failed_groups = []

    for group in groups:
        group_data = data[data[group_col] == group].copy()

        # F-087 fix: sort each group chronologically before building its CV.
        # time_series_global_cv() already sorts the full dataset; without the
        # same per-group sort here, a single group with interleaved/unsorted
        # dates raises ValueError from TimeSeriesCV and aborts the entire
        # nested CV. Mirror global_cv's sort to make nested CV robust.
        group_data = group_data.sort_values(date_column).reset_index(drop=True)

        try:
            cv_by_group[group] = time_series_cv(
                data=group_data,
                date_column=date_column,
                initial=initial,
                assess=assess,
                skip=skip,
                cumulative=cumulative,
                lag=lag,
                slice_limit=slice_limit,
                target=target,
                drop_na_target=drop_na_flag if target is not None else _DROP_NA_UNSET,
            )
        except ValueError as e:
            # Group has insufficient data
            failed_groups.append((group, str(e)))

    # Raise error if any groups failed
    if failed_groups:
        error_msg = f"Failed to create CV splits for {len(failed_groups)} group(s):\n"
        for group, error in failed_groups:
            error_msg += f"  - {group}: {error}\n"
        raise ValueError(error_msg)

    # Report success
    # L-F1 fix: use logging instead of print so notebooks/CI logs stay clean.
    total_splits = sum(len(cv) for cv in cv_by_group.values())
    _LOGGER.info(
        "Created CV splits for %d groups (%d total folds)",
        len(cv_by_group),
        total_splits,
    )

    return cv_by_group


def time_series_global_cv(
    data: pd.DataFrame,
    group_col: str,
    date_column: str,
    initial: Union[str, int, pd.Timedelta],
    assess: Union[str, int, pd.Timedelta],
    skip: Union[str, int, pd.Timedelta] = 0,
    cumulative: bool = True,
    lag: Union[str, int, pd.Timedelta] = 0,
    slice_limit: int = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
) -> Dict[str, TimeSeriesCV]:
    """
    Create time series cross-validation splits on full dataset for global modeling.

    This function creates CV splits on the FULL dataset (not per-group), then returns
    a dictionary where each group gets the same CV splits. This is designed to work
    with WorkflowSet.fit_global_resamples(), which fits a global model with group as
    a feature and evaluates performance per-group.

    Args:
        data: DataFrame with time series data
        group_col: Column name identifying groups (e.g., 'country', 'store_id')
        date_column: Name of date column
        initial: Initial training period size
            - int: Number of rows
            - str: Period like "2 years", "6 months"
            - Timedelta: pandas Timedelta
        assess: Assessment (test) period size
        skip: Gap between consecutive folds (default 0)
        cumulative: If True, use expanding window; if False, use rolling window
        lag: Gap between train and test (forecast horizon)
        slice_limit: Maximum number of folds (default None = all folds)
        target: Optional target column name. If provided and drop_na_target=True,
            rows with NaN in this column are removed before creating splits.
        drop_na_target: If True (default), drop rows with NaN target. Set False to keep them.

    Returns:
        Dictionary mapping group names to independent but equivalent TimeSeriesCV objects
        Example: {'USA': cv_1, 'Germany': cv_2, 'Japan': cv_3, ...}
        (all groups get equivalent CV splits built from the full dataset)

    Examples:
        >>> # Create CV splits on full dataset (global modeling)
        >>> cv_by_country = time_series_global_cv(
        ...     data=sales_data,
        ...     group_col='country',
        ...     date_column='date',
        ...     initial='18 months',
        ...     assess='3 months',
        ...     skip='2 months',
        ...     cumulative=False
        ... )
        >>>
        >>> # Use with WorkflowSet.fit_global_resamples()
        >>> from py_workflowsets import WorkflowSet
        >>> from py_yardstick import metric_set, rmse, mae
        >>>
        >>> wf_set = WorkflowSet.from_cross(
        ...     preproc=["sales ~ price", "sales ~ price + promotion"],
        ...     models=[linear_reg()]
        ... )
        >>>
        >>> results = wf_set.fit_global_resamples(
        ...     data=sales_data,
        ...     resamples=cv_by_country,
        ...     group_col='country',
        ...     metrics=metric_set(rmse, mae)
        ... )

    Notes:
        - Creates CV splits on the FULL dataset (all groups combined)
        - All groups get the same CV splits (same train/test indices)
        - fit_global_resamples() fits a global model, then evaluates per-group
        - Use this for global modeling (fit_global_resamples)
        - For per-group modeling, use time_series_nested_cv() instead

    Key Difference from time_series_nested_cv():
        - time_series_nested_cv(): Each group gets its own CV splits
        - time_series_global_cv(): All groups share the same CV splits
    """
    # Validate group column
    if group_col not in data.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    # Sort data by date column to ensure chronological order
    # (multi-group data may have interleaved dates after concatenation)
    data = data.sort_values(date_column).reset_index(drop=True)

    # Filter NaN-target rows up front (mirrors what time_series_cv() does
    # internally below) so that `groups` -- computed just after -- reflects
    # the rows that actually survive into the pooled CV dataset. Without
    # this, a group whose target is entirely NaN (e.g. a newly-added panel
    # member with only future placeholder rows) would still be silently
    # dropped by dropna() inside time_series_cv() while surviving in this
    # pre-filter `groups` list, producing a phantom cv_by_group[group] entry
    # whose underlying TimeSeriesCV.data contains zero rows for that group.
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=2)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=2)

    # Get unique groups (post-filtering, so a group removed entirely by the
    # NaN-target filter above does not produce a phantom CV entry)
    groups = data[group_col].unique()

    # Create CV splits on FULL dataset (not per-group)
    cv_global = time_series_cv(
        data=data,
        date_column=date_column,
        initial=initial,
        assess=assess,
        skip=skip,
        cumulative=cumulative,
        lag=lag,
        slice_limit=slice_limit,
        target=target,
        # Already resolved/warned above; do not warn a second time downstream.
        drop_na_target=drop_na_flag if target is not None else _DROP_NA_UNSET,
    )

    # Create an independent CV object per group (deep-copy) so that
    # downstream consumers can mutate one group's CV without affecting others.
    cv_by_group = {group: copy.deepcopy(cv_global) for group in groups}

    # Report success
    # L-F1 fix: use logging instead of print.
    _LOGGER.info(
        "Created global CV splits for %d groups (%d folds)",
        len(cv_by_group),
        len(cv_global),
    )

    return cv_by_group
