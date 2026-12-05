"""
Initial time series train/test split

Provides initial_time_split() for creating a single chronological train/test split.
"""

from typing import Union, Optional
import warnings
import pandas as pd
import numpy as np
from datetime import datetime

from py_rsample.split import Split, RSplit
from py_rsample.period_parser import parse_period

_DROP_NA_UNSET = object()


def _resolve_drop_na_target(drop_na_target, target, stacklevel: int = 3) -> bool:
    """Resolve the ``drop_na_target`` argument (sentinel default means True).

    ``drop_na_target`` only acts when ``target=`` names the column to check.
    If the caller passes it explicitly but gives no ``target``, it would be a
    silent no-op, so warn. The default (not passed) never warns.
    """
    if drop_na_target is _DROP_NA_UNSET:
        return True
    if target is None:
        warnings.warn(
            "drop_na_target was passed but has no effect because target= is None; "
            "pass target='<column>' to drop rows whose target is NaN.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return bool(drop_na_target)


def _filter_nan_target(
    data: pd.DataFrame, target: str, drop_na_target: bool, stacklevel: int = 3
) -> pd.DataFrame:
    """Filter rows where target column is NaN, with warning.

    Args:
        data: DataFrame to filter
        target: Target column name
        drop_na_target: Whether to drop NaN rows
        stacklevel: stacklevel for warning

    Returns:
        Filtered DataFrame (reset index) or original if no filtering needed
    """
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found in data columns")
    na_count = data[target].isna().sum()
    if na_count == len(data):
        raise ValueError(
            f"All {len(data)} rows have NaN in target column '{target}'. "
            f"Cannot create splits with no valid target data."
        )
    if na_count > 0 and drop_na_target:
        original_n = len(data)
        data = data.dropna(subset=[target]).reset_index(drop=True)
        warnings.warn(
            f"Dropped {na_count} row(s) where target column '{target}' is NaN "
            f"({original_n} -> {len(data)} rows). "
            f"Set drop_na_target=False to keep NaN target rows.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return data


def _parse_date_spec(
    date_spec: Union[str, datetime, pd.Timestamp, None],
    data: pd.DataFrame,
    date_column: str,
    reference: str = "start",
) -> Optional[pd.Timestamp]:
    """
    Parse a date specification into an actual timestamp.

    Args:
        date_spec: Date specification (absolute date, relative delta, or None)
        data: DataFrame containing the time series
        date_column: Name of the date column
        reference: Reference point ("start" or "end") for relative deltas

    Returns:
        Parsed timestamp or None

    Examples:
        - Absolute: datetime(2020, 1, 1), "2020-01-01"
        - Relative: "start + 1 year", "end - 3 months"
    """
    if date_spec is None:
        return None

    # Convert to string for processing
    if isinstance(date_spec, (datetime, pd.Timestamp)):
        return pd.Timestamp(date_spec)

    date_str = str(date_spec).strip()

    # Check if it's just "start" or "end"
    if date_str == "start":
        return pd.Timestamp(data[date_column].min())
    elif date_str == "end":
        return pd.Timestamp(data[date_column].max())

    # Check if it's a relative delta
    if "+" in date_str or ("-" in date_str and ("start" in date_str or "end" in date_str)):
        # Parse relative delta like "start + 1 year" or "end - 3 months"
        if "+" in date_str:
            parts = date_str.split("+")
            ref_str = parts[0].strip()
            delta_str = parts[1].strip()
            sign = 1
        else:
            parts = date_str.split("-", 1)
            ref_str = parts[0].strip()
            delta_str = parts[1].strip()
            sign = -1

        # Get reference date
        if ref_str == "start":
            ref_date = data[date_column].min()
        elif ref_str == "end":
            ref_date = data[date_column].max()
        else:
            raise ValueError(f"Unknown reference point: {ref_str}. Use 'start' or 'end'")

        # Parse delta
        delta_rows = parse_period(delta_str, data, date_column)

        # Calculate date by adding/subtracting rows
        date_series = data[date_column].sort_values()
        ref_idx = date_series.searchsorted(ref_date)
        target_idx = ref_idx + (sign * delta_rows)
        target_idx = max(0, min(target_idx, len(date_series) - 1))

        return pd.Timestamp(date_series.iloc[target_idx])

    # Try to parse as absolute date
    try:
        return pd.to_datetime(date_spec)
    except Exception as e:
        raise ValueError(f"Could not parse date specification '{date_spec}': {e}")


def _date_to_index(
    date: Union[pd.Timestamp, datetime, None],
    data: pd.DataFrame,
    date_column: str,
    position: str = "nearest",
) -> Optional[int]:
    """
    Convert a date to a row index in the data.

    Args:
        date: Timestamp to convert
        data: DataFrame containing the time series
        date_column: Name of the date column
        position: How to handle dates between data points
                 - "nearest": Use nearest date
                 - "before": Use last date before or equal to target
                 - "after": Use first date after or equal to target

    Returns:
        Row index or None
    """
    if date is None:
        return None

    date = pd.Timestamp(date)
    date_series = data[date_column]

    # Positions, not index labels: the data is in date order (checked by the
    # caller), so with repeated dates (a stacked panel) "before" must be the
    # LAST row of the boundary date and "after" the FIRST one, or one date
    # would straddle the cut. Labels may also repeat or be out of order.
    if position == "nearest":
        # Find nearest date
        return int(np.argmin((date_series - date).abs().to_numpy()))
    elif position == "before":
        # Find last date <= target
        mask = (date_series <= date).to_numpy()
        if not mask.any():
            raise ValueError(f"No dates on or before {date}")
        return int(np.flatnonzero(mask)[-1])
    elif position == "after":
        # Find first date >= target
        mask = (date_series >= date).to_numpy()
        if not mask.any():
            raise ValueError(f"No dates on or after {date}")
        return int(np.flatnonzero(mask)[0])
    else:
        raise ValueError(f"Unknown position: {position}. Use 'nearest', 'before', or 'after'")


def _snap_to_date_boundary(dates: np.ndarray, train_size: int) -> int:
    """Move a row-count cut so that no date has rows on both sides.

    ``dates`` is in ascending order. On a stacked panel several rows share a
    date; cutting at row ``train_size`` could put some series' rows for that
    date in training and the others in testing. The cut moves to the nearer
    boundary of that date (earlier on a tie), or to the other boundary when
    the nearer one would leave the training or the testing set empty.
    Unique dates leave ``train_size`` unchanged.
    """
    n = len(dates)
    if not 0 < train_size < n or dates[train_size - 1] != dates[train_size]:
        return train_size
    boundary = dates[train_size]
    lower = int(np.searchsorted(dates, boundary, side="left"))
    upper = int(np.searchsorted(dates, boundary, side="right"))
    candidates = sorted(
        (c for c in (lower, upper) if 0 < c < n),
        key=lambda c: (abs(c - train_size), c),
    )
    if not candidates:
        raise ValueError(
            "Every row has the same date, so a time split cannot put any date in "
            "the testing set."
        )
    return candidates[0]


def initial_time_split(
    data: pd.DataFrame,
    prop: Optional[float] = None,
    lag: Union[str, int, pd.Timedelta] = 0,
    date_column: Optional[str] = None,
    train_start: Union[str, datetime, pd.Timestamp, None] = None,
    train_end: Union[str, datetime, pd.Timestamp, None] = None,
    test_start: Union[str, datetime, pd.Timestamp, None] = None,
    test_end: Union[str, datetime, pd.Timestamp, None] = None,
    target: Optional[str] = None,
    drop_na_target: bool = _DROP_NA_UNSET,
    **kwargs,
) -> RSplit:
    """
    Create initial chronological train/test split for time series.

    Supports two modes:
    1. Proportion-based (prop/lag): Simple percentage split
    2. Explicit dates: Specify exact date ranges for train/test

    Args:
        data: DataFrame to split
        prop: Proportion for training (e.g., 0.75 for 75% train). If None,
              defaults to 0.75 (75% train / 25% test). With a date_column
              whose dates repeat (a stacked panel), the cut moves to the
              nearer date boundary so every row of one date falls on the
              same side; the stored prop stays the requested one.
        lag: Gap between train and test (forecast horizon). Applies in both
             modes: in Mode 1 it offsets the test start from train_size; in
             Mode 2 it is the minimum required gap between train_end and
             test_start -- if test_start is omitted it defaults to
             train_end + lag, and if test_start is given explicitly, a gap
             smaller than lag raises ValueError instead of being ignored.
             - int: Number of rows
             - str: Period like "1 month", "7 days"
             - Timedelta: pandas Timedelta
        date_column: Name of date column (required for explicit dates or period lags)
        train_start: Start date for training data (absolute or relative)
                    - Absolute: datetime, pd.Timestamp, or "2020-01-01"
                    - Relative: "start + 1 year", "end - 2 years"
        train_end: End date for training data (absolute or relative)
        test_start: Start date for testing data (absolute or relative). If
                    omitted, defaults to train_end + lag (see `lag` above).
        test_end: End date for testing data (absolute or relative)
        target: Optional name of the target/outcome column. When provided (and
              drop_na_target=True), rows where the target is NaN are removed
              before computing split indices.
        drop_na_target: If True (default) and target is set, drop rows with NaN
              in the target column. Set to False to keep NaN target rows.
        **kwargs: Additional arguments (for compatibility)

    Returns:
        RSplit object with training/testing methods

    Raises:
        ValueError: If parameters are invalid or date column is missing

    Examples:
        >>> # Mode 1: Proportion-based (backward compatible)
        >>> split = initial_time_split(sales_data, prop=0.75)
        >>> train = split.training()
        >>> test = split.testing()

        >>> # With lag (forecast horizon)
        >>> split = initial_time_split(
        ...     sales_data,
        ...     prop=0.8,
        ...     lag="1 month",
        ...     date_column="date"
        ... )

        >>> # Mode 2: Explicit dates - absolute dates
        >>> split = initial_time_split(
        ...     sales_data,
        ...     date_column="date",
        ...     train_start="2020-01-01",
        ...     train_end="2021-12-31",
        ...     test_start="2022-01-01",
        ...     test_end="2022-06-30"
        ... )

        >>> # Relative deltas from data boundaries
        >>> split = initial_time_split(
        ...     sales_data,
        ...     date_column="date",
        ...     train_start="start",
        ...     train_end="start + 2 years",
        ...     test_start="start + 2 years + 1 month",
        ...     test_end="end"
        ... )

        >>> # Mix of absolute and relative
        >>> split = initial_time_split(
        ...     sales_data,
        ...     date_column="date",
        ...     train_start="2020-01-01",
        ...     train_end="end - 6 months",
        ...     test_start="end - 6 months + 1 week",
        ...     test_end="end"
        ... )
    """
    # Filter NaN target rows if target column is specified
    drop_na_flag = _resolve_drop_na_target(drop_na_target, target, stacklevel=2)
    if target is not None and drop_na_flag:
        data = _filter_nan_target(data, target, drop_na_flag, stacklevel=2)

    if len(data) < 2:
        raise ValueError("Data must have at least 2 rows")

    # Validate date column is sorted in ascending order (prevents future leakage).
    # Applies to both proportion-based and explicit-date modes when a date column
    # is provided; behavior is unchanged when date_column is None.
    if date_column is not None and date_column in data.columns:
        date_values = data[date_column].values
        if len(date_values) > 1 and not np.all(date_values[:-1] <= date_values[1:]):
            raise ValueError(
                f"Date column '{date_column}' is not sorted in ascending order. "
                f"Initial time split requires chronologically ordered data. "
                f"Sort your data first with: data = data.sort_values('{date_column}').reset_index(drop=True)"
            )

    n = len(data)

    # Parse lag to row count. Shared by both modes: Mode 1 (proportion-based)
    # uses it to offset the test start from train_size; Mode 2 (explicit
    # dates) uses it as the minimum required gap between train_end and
    # test_start (see below) so `lag` is never silently dropped just because
    # an explicit date bound was also supplied.
    if lag != 0:
        if date_column is None and not isinstance(lag, int):
            raise ValueError("date_column required when lag is specified as string or Timedelta")
        lag_rows = parse_period(lag, data, date_column) if date_column else lag
    else:
        lag_rows = 0

    # Validate lag: a negative lag would overlap train/test and leak data.
    # The date_column/string branch is validated by parse_period; the
    # integer-lag branch is not, so guard it explicitly here (mirrors the
    # TimeSeriesCV lag >= 0 check).
    if lag_rows < 0:
        raise ValueError(f"lag must be non-negative, got {lag_rows}")

    # Determine which mode to use
    explicit_dates_provided = any(
        [
            train_start is not None,
            train_end is not None,
            test_start is not None,
            test_end is not None,
        ]
    )

    if explicit_dates_provided:
        # Mode 2: Explicit date ranges
        if date_column is None:
            raise ValueError("date_column required when using explicit date ranges")

        if date_column not in data.columns:
            raise ValueError(f"Date column '{date_column}' not found in data")

        # Parse date specifications
        train_start_ts = _parse_date_spec(train_start or "start", data, date_column)
        train_end_ts = _parse_date_spec(train_end, data, date_column) if train_end else None
        test_start_ts = _parse_date_spec(test_start, data, date_column) if test_start else None
        test_end_ts = _parse_date_spec(test_end or "end", data, date_column)

        # Convert dates to indices
        train_start_idx = _date_to_index(train_start_ts, data, date_column, "after")
        train_end_idx = (
            _date_to_index(train_end_ts, data, date_column, "before") if train_end_ts else None
        )
        test_start_idx = (
            _date_to_index(test_start_ts, data, date_column, "after") if test_start_ts else None
        )
        test_end_idx = _date_to_index(test_end_ts, data, date_column, "before")

        # Default: if train_end not specified, use data end
        if train_end_idx is None:
            train_end_idx = n - 1

        # Default: if test_start not specified, start after train_end,
        # honoring `lag` as the minimum forecast-horizon gap (rows train_end+1
        # .. train_end+lag_rows are excluded from both train and test, mirroring
        # Mode 1's gap semantics).
        if test_start_idx is None:
            test_start_idx = train_end_idx + 1 + lag_rows
            dates = data[date_column].to_numpy()
            if lag_rows > 0 and 0 < test_start_idx < n:
                # As in Mode 1: a lag ending inside a date moves the test start
                # past that date, so no date is split between gap and test.
                if dates[test_start_idx] == dates[test_start_idx - 1]:
                    test_start_idx = int(
                        np.searchsorted(dates, dates[test_start_idx], side="right")
                    )
        elif lag_rows > 0:
            # test_start was given explicitly alongside a non-zero lag: don't
            # silently ignore the requested gap -- validate it instead.
            gap_rows = test_start_idx - train_end_idx - 1
            if gap_rows < lag_rows:
                raise ValueError(
                    f"test_start ({test_start}) leaves a gap of {gap_rows} row(s) after "
                    f"train_end ({train_end}), which is smaller than the requested lag "
                    f"({lag_rows} row(s)). Increase test_start, reduce train_end, or lower lag."
                )

        # Validate indices
        if train_start_idx >= train_end_idx:
            raise ValueError(f"train_start ({train_start}) must be before train_end ({train_end})")
        if test_start_idx > test_end_idx:
            raise ValueError(
                f"test_start ({test_start}) must be before or equal to test_end ({test_end})"
            )
        if test_start_idx <= train_end_idx:
            raise ValueError(f"test_start ({test_start}) must be after train_end ({train_end})")

        # Create indices
        in_id = np.arange(train_start_idx, train_end_idx + 1)
        out_id = np.arange(test_start_idx, test_end_idx + 1)

    else:
        # Mode 1: Proportion-based (backward compatible)
        # lag_rows already parsed/validated above (shared with Mode 2)

        # Determine training size
        if prop is None:
            # Use default: all data minus assessment (1/4 of data)
            prop = 0.75

        if not 0 < prop < 1:
            raise ValueError(f"prop must be between 0 and 1, got {prop}")

        # Calculate split point
        train_size = int(n * prop)
        if date_column is not None and date_column in data.columns:
            train_size = _snap_to_date_boundary(data[date_column].to_numpy(), train_size)

        if train_size < 1:
            raise ValueError(f"Training size is {train_size}, need at least 1 row")

        if train_size + lag_rows >= n:
            raise ValueError(
                f"Training size ({train_size}) + lag ({lag_rows}) >= total rows ({n}). "
                f"Not enough data for test set."
            )

        # Create indices
        # Training: rows 0 to train_size-1
        # Gap: rows train_size to train_size+lag_rows-1 (excluded from both)
        # Testing: rows train_size+lag_rows to end
        test_start = train_size + lag_rows
        if lag_rows > 0 and date_column is not None and date_column in data.columns:
            # Keep every row of the first test date in the test set (or the gap).
            dates = data[date_column].to_numpy()
            if 0 < test_start < n and dates[test_start] == dates[test_start - 1]:
                test_start = int(np.searchsorted(dates, dates[test_start], side="right"))
        in_id = np.arange(train_size)
        out_id = np.arange(test_start, n)

        if len(out_id) == 0:
            raise ValueError("No rows left for testing after applying lag")

    # Create split
    split = Split(data=data, in_id=in_id, out_id=out_id, id="Split1")
    if prop is not None and not explicit_dates_provided:
        stored_prop = float(prop)
    else:
        stored_prop = len(in_id) / float(n)

    return RSplit(
        split,
        rsplit_class="initial_time_split",
        split_args={"prop": stored_prop, "lag": int(lag_rows)},
    )
