"""
Period parsing utilities for time series resampling

Converts period strings like "1 year", "3 months", "14 days" to pandas Timedeltas
or row counts for use in time series cross-validation.
"""

import re
from typing import Union
import pandas as pd


def parse_period(
    period: Union[str, int, pd.Timedelta], data: pd.DataFrame, date_column: str
) -> int:
    """
    Parse a period specification to number of rows.

    Supports three formats:
    1. Integer: Direct row count (e.g., 100 means 100 rows)
    2. Timedelta: pandas Timedelta object
    3. String: Period string like "1 year", "3 months", "14 days"

    Args:
        period: Period specification (int, Timedelta, or string)
        data: DataFrame with time series data
        date_column: Name of date column in data

    Returns:
        Number of rows corresponding to the period

    Raises:
        ValueError: If period format is invalid or date column not found

    Examples:
        >>> parse_period(100, df, "date")  # 100 rows
        100

        >>> parse_period("1 year", df, "date")  # Rows spanning 1 year
        365

        >>> parse_period(pd.Timedelta(30, unit="D"), df, "date")  # 30 days worth
        30
    """
    # If already an integer, return directly
    if isinstance(period, int):
        if period < 0:
            raise ValueError(f"Period must be positive, got {period}")
        return period

    # Validate date column exists
    if date_column not in data.columns:
        raise ValueError(
            f"Date column '{date_column}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        raise ValueError(
            f"Column '{date_column}' must be datetime type, got {data[date_column].dtype}"
        )

    # Convert string to Timedelta if needed
    if isinstance(period, str):
        period_td = _parse_period_string(period)
    elif isinstance(period, pd.Timedelta):
        period_td = period
    else:
        raise ValueError(f"Period must be int, str, or Timedelta, got {type(period)}")

    # A negative Timedelta (only reachable via the Timedelta branch -- the
    # string regex in _parse_period_string rejects a leading minus sign) must
    # be rejected here, mirroring the int branch's negativity check above.
    # Without this, _timedelta_to_rows' `max(1, target_rows)` floor would
    # silently clamp it to a positive 1-row result instead of raising.
    if period_td < pd.Timedelta(0):
        raise ValueError(f"Period must be non-negative, got {period_td}")

    # Convert Timedelta to row count based on data
    return _timedelta_to_rows(period_td, data, date_column)


def _parse_period_string(period_str: str) -> pd.Timedelta:
    """
    Parse period string to Timedelta.

    Supported formats:
    - "N year(s)", "N month(s)", "N week(s)", "N day(s)"
    - "N hour(s)", "N minute(s)", "N second(s)"

    Args:
        period_str: Period string (e.g., "1 year", "3 months", "14 days")

    Returns:
        pandas Timedelta

    Raises:
        ValueError: If period string format is invalid

    Examples:
        >>> _parse_period_string("1 year")
        Timedelta('365 days 00:00:00')

        >>> _parse_period_string("3 months")
        Timedelta('90 days 00:00:00')

        >>> _parse_period_string("14 days")
        Timedelta('14 days 00:00:00')
    """
    # Clean and normalize the string
    period_str = period_str.strip().lower()

    # Parse pattern: <number> <unit>
    pattern = r"^(\d+)\s*(year|month|week|day|hour|minute|second)s?$"
    match = re.match(pattern, period_str)

    if not match:
        raise ValueError(
            f"Invalid period format: '{period_str}'. "
            f"Expected format: '<number> <unit>' (e.g., '1 year', '3 months', '14 days')"
        )

    value = int(match.group(1))
    unit = match.group(2)

    # Convert to Timedelta.
    # Months and years stay approximate (30 days and 365 days).
    # ``pd.Timedelta(days=...)`` builds a NumPy timedelta with unit
    # "generic", which NumPy warns will become an error. ``to_timedelta``
    # takes an explicit unit and stays silent.
    if unit == "year":
        return pd.to_timedelta(value * 365, unit="D")
    elif unit == "month":
        return pd.to_timedelta(value * 30, unit="D")
    elif unit == "week":
        return pd.to_timedelta(value, unit="W")
    elif unit == "day":
        return pd.to_timedelta(value, unit="D")
    elif unit == "hour":
        return pd.to_timedelta(value, unit="h")
    elif unit == "minute":
        return pd.to_timedelta(value, unit="m")
    elif unit == "second":
        return pd.to_timedelta(value, unit="s")
    else:
        raise ValueError(f"Unknown time unit: {unit}")


def _timedelta_to_rows(timedelta: pd.Timedelta, data: pd.DataFrame, date_column: str) -> int:
    """
    Convert Timedelta to number of rows based on data frequency.

    Args:
        timedelta: pandas Timedelta
        data: DataFrame with time series data
        date_column: Name of date column

    Returns:
        Number of rows corresponding to the timedelta

    Raises:
        ValueError: If data has fewer than 2 rows
    """
    if len(data) < 2:
        raise ValueError("Data must have at least 2 rows to infer frequency")

    # Get date column as Series
    dates = data[date_column]

    # Calculate time span from start to end
    time_span = dates.iloc[-1] - dates.iloc[0]

    if time_span == pd.Timedelta(0):
        raise ValueError("All dates in data are identical")

    # Calculate approximate rows per timedelta
    # rows_per_unit = (n_rows - 1) / time_span
    # target_rows = timedelta * rows_per_unit
    n_rows = len(data)
    rows_per_timedelta = (n_rows - 1) / time_span.total_seconds()
    target_rows = round(timedelta.total_seconds() * rows_per_timedelta)

    # Ensure at least 1 row
    return max(1, target_rows)
