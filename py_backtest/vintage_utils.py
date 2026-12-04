"""
Utility functions for handling data vintages in backtesting.

Provides functions for selecting appropriate vintages, creating synthetic
vintage data, and validating vintage datasets.
"""

from typing import List, Optional, Union
import pandas as pd
import numpy as np
import warnings
from py_rsample.period_parser import _parse_period_string


def _normalize_group_by(
    group_by: Optional[Union[str, List[str]]],
) -> Optional[List[str]]:
    """Normalize a ``group_by`` spec to a list of column names (or ``None``).

    Mirrors ``py_recipes.steps._panel_mixin._normalize_group_by`` (same
    ``group_by: Optional[Union[str, List[str]]] = None`` convention used by
    the panel-aware recipe steps) without adding a py_backtest -> py_recipes
    import.
    """
    if group_by is None:
        return None
    if isinstance(group_by, str):
        return [group_by] if group_by else None
    cols = [c for c in group_by if c]
    return cols or None


def _resolve_renamed_arg(
    func_name: str,
    new_name: str,
    new_value,
    old_name: str,
    old_value,
    *,
    stacklevel: int = 3,
):
    """Alias-resolution helper shared by every renamed column argument.

    Returns the effective value. Using the legacy ``old_name`` emits one
    ``DeprecationWarning`` naming ``new_name``; supplying both raises
    ``TypeError``. ``stacklevel=3`` points the warning at the caller of the
    public function that called this helper.
    """
    if new_value is not None and old_value is not None:
        raise TypeError(
            f"{func_name} received both `{new_name}` and `{old_name}`; "
            f"pass only one (prefer `{new_name}`)."
        )
    if old_value is not None:
        warnings.warn(
            f"`{old_name}` is deprecated; use `{new_name}` instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return old_value
    return new_value


def _resolve_date_column(
    func_name: str,
    date_column: Optional[str],
    date_col: Optional[str],
    required: bool = True,
) -> Optional[str]:
    """NB-F1 alias-resolution helper for ``date_col`` -> ``date_column``.

    Raises TypeError on both-supplied and (if ``required``) on neither-supplied.
    """
    resolved = _resolve_renamed_arg(
        func_name, "date_column", date_column, "date_col", date_col, stacklevel=4
    )
    if resolved is None and required:
        raise TypeError(f"{func_name} missing required argument: 'date_column'")
    return resolved


def validate_vintage_data(
    data: pd.DataFrame,
    as_of_col: str,
    date_column: Optional[str] = None,
    *,
    date_col: Optional[str] = None,
) -> None:
    """
    Validate vintage dataset has required columns and correct structure.

    Args:
        data: DataFrame with vintage data
        as_of_col: Name of vintage date column (as_of_date)
        date_column: Name of observation date column (date). Canonical kwarg.
        date_col: Deprecated alias for ``date_column``. Emits
            :class:`DeprecationWarning` when used.

    Raises:
        ValueError: If data structure is invalid
        TypeError: If both ``date_column`` and ``date_col`` are supplied,
            or if neither is supplied.

    Examples:
        >>> validate_vintage_data(df, "as_of_date", date_column="date")
    """
    # NB-F1: accept `date_col` as a deprecated alias for `date_column`
    date_column = _resolve_date_column(
        "validate_vintage_data()", date_column, date_col, required=True
    )

    # Check required columns exist
    if as_of_col not in data.columns:
        raise ValueError(
            f"Vintage date column '{as_of_col}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    if date_column not in data.columns:
        raise ValueError(
            f"Observation date column '{date_column}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    # Check columns are datetime
    if not pd.api.types.is_datetime64_any_dtype(data[as_of_col]):
        raise ValueError(
            f"Vintage date column '{as_of_col}' must be datetime type, "
            f"got {data[as_of_col].dtype}"
        )

    if not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        raise ValueError(
            f"Observation date column '{date_column}' must be datetime type, "
            f"got {data[date_column].dtype}"
        )

    for column, label in ((as_of_col, "Vintage date"), (date_column, "Observation date")):
        n_missing = int(data[column].isna().sum())
        if n_missing:
            raise ValueError(
                f"{label} column '{column}' has {n_missing} missing value(s). "
                "Every row needs a real timestamp."
            )

    # Check chronology: as_of_date >= date (can't have vintage before observation)
    invalid_rows = data[data[as_of_col] < data[date_column]]
    if len(invalid_rows) > 0:
        n_invalid = len(invalid_rows)
        example = invalid_rows.iloc[0]
        raise ValueError(
            f"Found {n_invalid} rows where as_of_date < date (chronology violation). "
            f"Cannot have vintage from before observation date.\n"
            f"Example: as_of_date={example[as_of_col]}, date={example[date_column]}"
        )

    # Check for at least one vintage per observation date
    n_observations = data[date_column].nunique()
    if n_observations == 0:
        raise ValueError("Data contains no unique observation dates")


def get_latest_vintage_data(
    data: pd.DataFrame,
    as_of_col: str = "as_of_date",
    date_column: Optional[str] = None,
    *,
    date_col: Optional[str] = None,
    group_col: Optional[Union[str, List[str]]] = None,
    group_by: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Get all observations with their most recent vintage for production use.

    This is a convenience wrapper around select_vintage() that handles the common
    use case of getting the latest available data for each observation date.

    WARNING: Do NOT use `data[data[as_of_col] == data[as_of_col].max()]` to get
    the latest vintage - this only returns observations from the most recent
    as_of_date, missing all historical observations.

    Args:
        data: Vintage DataFrame with multiple vintages per observation
        as_of_col: Name of vintage date column (default: "as_of_date")
        date_column: Name of observation date column (default: "date"). Canonical
            kwarg.
        date_col: Deprecated alias for ``date_column``. Emits
            :class:`DeprecationWarning` when used.
        group_col: Optional panel/series identifier column(s). When the data is
            panel/multi-series (multiple groups sharing the same observation
            dates and as_of dates), pass the group column(s) here so the
            latest-vintage selection is computed per (group, date) instead of
            collapsing every group down to a single row per date.
        group_by: Deprecated alias for ``group_col``. Emits
            :class:`DeprecationWarning` when used.

    Returns:
        DataFrame with one row per unique (group, observation date) pair, using
        the most recent vintage available for each observation.

    Examples:
        >>> # WRONG - common mistake that returns only ~1 row!
        >>> wrong = vintage_df[vintage_df['as_of_date'] == vintage_df['as_of_date'].max()]
        >>>
        >>> # CORRECT - use this function
        >>> from py_backtest import get_latest_vintage_data
        >>> latest = get_latest_vintage_data(vintage_df)
        >>> print(f"Got {len(latest)} observations")  # Returns all observations
        >>>
        >>> # Panel/multi-series data - pass group_col so groups aren't collapsed
        >>> latest = get_latest_vintage_data(panel_vintage_df, group_col="region")
    """
    # NB-F1: accept `date_col` as a deprecated alias for `date_column`.
    # Default the canonical name to "date" when both are omitted, matching the
    # pre-v0.9.8 default.
    if date_column is None and date_col is None:
        date_column = "date"
    else:
        date_column = _resolve_date_column(
            "get_latest_vintage_data()", date_column, date_col, required=True
        )
    group_col = _resolve_renamed_arg(
        "get_latest_vintage_data()", "group_col", group_col, "group_by", group_by
    )
    return select_vintage(
        data=data,
        as_of_col=as_of_col,
        date_column=date_column,
        vintage_date=pd.Timestamp.now(),
        vintage_selection="latest",
        group_col=group_col,
    )


def final_revision_metrics(
    vintage_data: pd.DataFrame,
    *,
    actual_col: str,
    pred_col: str,
    as_of_col: str = "as_of_date",
    date_column: str = "date",
    group_col: Optional[Union[str, List[str]]] = None,
    group_by: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """Score predictions against the last revision of each observation date.

    Uses :func:`get_latest_vintage_data` so panel series are not collapsed
    when ``group_col`` is set (``group_by`` is a deprecated alias). Returns one
    row per metric (rmse, mae) plus the number of paired observations.
    """
    group_col = _resolve_renamed_arg(
        "final_revision_metrics()", "group_col", group_col, "group_by", group_by
    )
    latest = get_latest_vintage_data(
        vintage_data,
        as_of_col=as_of_col,
        date_column=date_column,
        group_col=group_col,
    )
    if actual_col not in latest.columns or pred_col not in latest.columns:
        raise ValueError(
            f"final_revision_metrics needs {actual_col!r} and {pred_col!r} on vintage data"
        )
    actual = pd.to_numeric(latest[actual_col], errors="coerce")
    pred = pd.to_numeric(latest[pred_col], errors="coerce")
    mask = actual.notna() & pred.notna()
    err = actual[mask] - pred[mask]
    n = int(mask.sum())
    rmse = float(np.sqrt((err**2).mean())) if n else float("nan")
    mae = float(err.abs().mean()) if n else float("nan")
    return pd.DataFrame(
        [{"metric": "rmse", "value": rmse, "n": n}, {"metric": "mae", "value": mae, "n": n}]
    )


def select_vintage(
    data: pd.DataFrame,
    as_of_col: str,
    date_column: Optional[str] = None,
    vintage_date: Optional[pd.Timestamp] = None,
    vintage_selection: str = "latest",
    *,
    date_col: Optional[str] = None,
    group_col: Optional[Union[str, List[str]]] = None,
    group_by: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Select appropriate vintage for given forecast date.

    Args:
        data: Full vintage dataset
        as_of_col: Vintage date column name
        date_column: Observation date column name. Canonical kwarg.
        vintage_date: Forecast date (point in time to simulate)
        vintage_selection: Strategy for selecting vintage
            - "latest": Most recent vintage available <= vintage_date
            - "exact": Exact as_of_date match (requires exact vintage)
        date_col: Deprecated alias for ``date_column``. Emits
            :class:`DeprecationWarning` when used.
        group_col: Optional panel/series identifier column(s). Panel/multi-series
            vintage data has multiple groups (regions, products, ...) sharing
            the same observation dates and as_of dates. Without ``group_col``,
            the "latest" strategy's ``groupby(date_column).idxmax()`` keeps only
            ONE row per unique date -- silently collapsing every other group
            down to whichever one happens to win the (possibly tied) idxmax,
            with no warning (the diagnostic below only compares unique-date
            counts, which are unchanged by the collapse). Pass ``group_col`` so
            the latest-vintage selection is computed per (group, date) instead.
        group_by: Deprecated alias for ``group_col``. Emits
            :class:`DeprecationWarning` when used.

    Returns:
        DataFrame with one row per unique (group, observation date) pair
        (selected vintage); one row per unique observation date when
        ``group_col`` is not given.

    Raises:
        ValueError: If vintage_selection is invalid or no data available

    Examples:
        >>> # Get latest vintage available on 2023-01-15
        >>> train_data = select_vintage(
        ...     data=vintage_df,
        ...     as_of_col="as_of_date",
        ...     date_column="date",
        ...     vintage_date=pd.Timestamp("2023-01-15"),
        ...     vintage_selection="latest"
        ... )
        >>>
        >>> # Panel/multi-series data - pass group_col so groups aren't collapsed
        >>> train_data = select_vintage(
        ...     data=panel_vintage_df,
        ...     as_of_col="as_of_date",
        ...     date_column="date",
        ...     vintage_date=pd.Timestamp("2023-01-15"),
        ...     vintage_selection="latest",
        ...     group_col="region",
        ... )
    """
    # NB-F1: accept `date_col` as a deprecated alias for `date_column`
    date_column = _resolve_date_column("select_vintage()", date_column, date_col, required=True)
    if vintage_date is None:
        raise TypeError("select_vintage() missing required argument: 'vintage_date'")

    group_col = _resolve_renamed_arg(
        "select_vintage()", "group_col", group_col, "group_by", group_by
    )
    group_cols = _normalize_group_by(group_col)
    key_cols = (group_cols or []) + [date_column]

    if vintage_selection == "latest":
        # For each observation date (and group, if group_by given), get most
        # recent vintage available <= vintage_date
        # reset_index: idxmax returns index LABELS; on a non-unique index
        # .loc would return every row carrying that label (duplicated rows).
        filtered = data[data[as_of_col] <= vintage_date].copy().reset_index(drop=True)

        if len(filtered) == 0:
            raise ValueError(
                f"No vintage data available for vintage_date={vintage_date}. "
                f"Earliest as_of_date in data: {data[as_of_col].min()}"
            )

        # Group by (group_cols + observation date), keep row with latest as_of_date.
        # key_cols is always a list (even a bare [date_column]) so this is a
        # single code path for both panel and non-panel data.
        idx = filtered.groupby(key_cols)[as_of_col].idxmax()
        result = filtered.loc[idx].reset_index(drop=True)

        # Warn if some (group, observation date) combinations in the input data
        # have no vintage available. Comparing raw unique-date counts alone
        # (the pre-group_by diagnostic) can't detect a per-group shortfall --
        # e.g. 3 unique dates in, 3 unique dates out, but one group's rows for
        # some of those dates are still missing -- so compare unique key_cols
        # (group + date) combinations instead when group_by is given.
        if group_cols:
            expected_keys = data[key_cols].drop_duplicates().shape[0]
            actual_keys = result[key_cols].drop_duplicates().shape[0]
            if actual_keys < expected_keys:
                warnings.warn(
                    f"Vintage selection returned {actual_keys} (group, date) combinations "
                    f"but {expected_keys} exist in the data. "
                    f"{expected_keys - actual_keys} combination(s) have no vintage available "
                    f"at {vintage_date} and were dropped.",
                    UserWarning,
                )
        else:
            expected_dates = data[date_column].nunique()
            actual_dates = result[date_column].nunique()
            if actual_dates < expected_dates:
                warnings.warn(
                    f"Vintage selection returned {actual_dates} observations but {expected_dates} "
                    f"unique dates exist in the date range. {expected_dates - actual_dates} "
                    f"observation(s) have no vintage available at {vintage_date} and were dropped.",
                    UserWarning,
                )

        return result

    elif vintage_selection == "exact":
        # Use exact as_of_date match
        result = data[data[as_of_col] == vintage_date].copy()

        if len(result) == 0:
            raise ValueError(
                f"No vintage data with exact as_of_date={vintage_date}. "
                f"Available vintages: {sorted(data[as_of_col].unique())}"
            )

        # Same shortfall check as "latest". A date count hides a group that
        # missed this as-of when another group still has the date.
        if group_cols:
            expected_keys = data[key_cols].drop_duplicates().shape[0]
            actual_keys = result[key_cols].drop_duplicates().shape[0]
            if actual_keys < expected_keys:
                warnings.warn(
                    f"Vintage selection returned {actual_keys} (group, date) combinations "
                    f"but {expected_keys} exist in the data. "
                    f"{expected_keys - actual_keys} combination(s) have no vintage available "
                    f"at {vintage_date} and were dropped.",
                    UserWarning,
                )
        else:
            expected_dates = data[date_column].nunique()
            actual_dates = result[date_column].nunique()
            if actual_dates < expected_dates:
                warnings.warn(
                    f"Vintage selection returned {actual_dates} observations but {expected_dates} "
                    f"unique dates exist in the date range. {expected_dates - actual_dates} "
                    f"observation(s) have no vintage available at {vintage_date} and were dropped.",
                    UserWarning,
                )

        return result.reset_index(drop=True)

    else:
        raise ValueError(
            f"Unknown vintage_selection: '{vintage_selection}'. " f"Supported: 'latest', 'exact'"
        )


def create_vintage_data(
    final_data: pd.DataFrame,
    date_column: Optional[str] = None,
    n_revisions: int = 3,
    revision_std: float = 0.05,
    revision_lag: Union[str, pd.Timedelta] = "1 month",
    as_of_col: str = "as_of_date",
    seed: Optional[int] = None,
    *,
    date_col: Optional[str] = None,
    noise_cols: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Generate synthetic vintage data from final/revised data.

    Creates multiple vintages per observation by adding measurement noise
    that decreases over time (earlier vintages are noisier).

    Args:
        final_data: DataFrame with final/revised data
        date_column: Name of date column in final_data (canonical; preferred).
        n_revisions: Number of vintages per observation (including final)
        revision_std: Standard deviation of revision noise as fraction of value
            (e.g., 0.05 = 5% noise)
        revision_lag: Time between revisions (e.g., "1 month")
        as_of_col: Name for vintage date column in output
        seed: Optional integer seed for the local random number generator used to
            draw the synthetic measurement noise. Pass an int for reproducible
            vintages; ``None`` (default) draws fresh, non-deterministic noise.
        noise_cols: Columns that receive revision noise. Default ``None`` noises
            every floating-point column except ``date_column``; integer and
            boolean columns (calendar fields such as month, ids, flags) stay
            constant across vintages. Pass a name or list to choose the columns
            explicitly (an integer column named here is noised too).
        date_col: Deprecated alias for ``date_column``. Emits
            :class:`DeprecationWarning` when used. Kept for back-compat with
            pre-v0.9.8 call sites.

    Returns:
        DataFrame with vintage data structure:
        - as_of_date: Vintage date column
        - date: Observation date column
        - All columns from final_data

    Examples:
        >>> # Create 3 vintages with 5% noise, 1 month apart
        >>> vintage_df = create_vintage_data(
        ...     final_data=df,
        ...     date_column="date",
        ...     n_revisions=3,
        ...     revision_std=0.05,
        ...     revision_lag="1 month"
        ... )
    """
    # NB-F1: accept `date_col` as a deprecated alias for `date_column`
    date_column = _resolve_date_column(
        "create_vintage_data()", date_column, date_col, required=True
    )

    if n_revisions < 1:
        raise ValueError(f"n_revisions must be at least 1, got {n_revisions}")

    if revision_std < 0:
        raise ValueError(f"revision_std must be non-negative, got {revision_std}")

    if date_column not in final_data.columns:
        raise ValueError(
            f"Date column '{date_column}' not found in final_data. "
            f"Available columns: {list(final_data.columns)}"
        )

    if len(final_data) == 0:
        raise ValueError(
            "create_vintage_data(): final_data has zero rows; need at least one "
            "observation to generate vintages."
        )

    # Parse revision lag
    if isinstance(revision_lag, str):
        revision_lag_td = _parse_period_string(revision_lag)
    elif isinstance(revision_lag, pd.Timedelta):
        revision_lag_td = revision_lag
    else:
        raise ValueError(f"revision_lag must be str or Timedelta, got {type(revision_lag)}")

    if noise_cols is None:
        noise_set = {
            c
            for c in final_data.columns
            if c != date_column and pd.api.types.is_float_dtype(final_data[c])
        }
    else:
        noise_set = set([noise_cols] if isinstance(noise_cols, str) else noise_cols)
        missing = sorted(c for c in noise_set if c not in final_data.columns)
        if missing:
            raise ValueError(f"noise_cols not found in final_data: {missing}")
        non_numeric = sorted(
            c
            for c in noise_set
            if c == date_column or not pd.api.types.is_numeric_dtype(final_data[c])
        )
        if non_numeric:
            raise ValueError(f"noise_cols must be numeric non-date columns: {non_numeric}")

    # RNG selection (F-028):
    #   - seed given  -> a local default_rng(seed) for explicit, isolated
    #     reproducibility (the new feature).
    #   - seed is None -> delegate to the GLOBAL np.random module, preserving the
    #     historical contract that callers can make output reproducible with
    #     np.random.seed(...) before calling. (Using default_rng(None) here would
    #     ignore the global seed and silently break that contract — it regressed
    #     test_same_seed_same_results.)
    rng = np.random.default_rng(seed) if seed is not None else np.random

    # Create vintages
    vintage_rows = []

    for _, row in final_data.iterrows():
        obs_date = row[date_column]

        # Create n_revisions vintages for this observation
        for revision_num in range(n_revisions):
            # Calculate as_of_date for this vintage
            # First vintage is right after observation date
            # Subsequent vintages are spaced by revision_lag
            as_of_date = obs_date + (revision_num * revision_lag_td)

            # Create noisy version of data (earlier vintages are noisier)
            vintage_row = row.copy()
            vintage_row[as_of_col] = as_of_date

            # Add measurement noise to the selected columns (floats by default)
            # Noise decreases with later revisions (final revision has no noise)
            if revision_num < n_revisions - 1:
                # Calculate noise factor (earlier vintages have more noise)
                noise_factor = (n_revisions - revision_num) / n_revisions

                for col in final_data.columns:
                    if col in noise_set:
                        # Add proportional noise
                        value = row[col]
                        if pd.notna(value) and value != 0:
                            noise = rng.normal(0, abs(value) * revision_std * noise_factor)
                            vintage_row[col] = value + noise

            vintage_rows.append(vintage_row)

    # Combine into DataFrame
    vintage_df = pd.DataFrame(vintage_rows)

    # Reorder columns: as_of_date, date, then rest
    other_cols = [col for col in vintage_df.columns if col not in [as_of_col, date_column]]
    vintage_df = vintage_df[[as_of_col, date_column] + other_cols]

    # Sort by date, then as_of_date
    vintage_df = vintage_df.sort_values([date_column, as_of_col]).reset_index(drop=True)

    return vintage_df
