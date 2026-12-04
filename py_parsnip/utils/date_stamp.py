"""
Canonical date-stamping helper for engine ``extract_outputs``.

BUG-002 (and its Theme-R siblings) were all the same mistake: stamping the
observation-level ``date`` column with a LEADING slice of the original training
dates (``dates[:len(train_df)]``) when row-dropping recipe steps (``step_lag`` +
``step_naomit``, ``step_diff``, rolling/expanding warm-up) mean the surviving
baked rows are actually the LAST ``len(train_df)`` rows of the original data.

This module provides the single canonical implementation so no engine has to
inline the tail-slice again. The ``tests/test_architecture`` guard asserts that
engine modules do not reintroduce the leading-slice pattern.
"""

from typing import Optional

import pandas as pd


def first_datetime_column(df: Optional[pd.DataFrame]) -> Optional[str]:
    """Return the name of the first datetime64 column in ``df``, or None."""
    if df is None:
        return None
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col  # type: ignore[no-any-return]
    return None


def stamp_train_dates(
    train_df: pd.DataFrame,
    original_training_data: Optional[pd.DataFrame],
    column: str = "date",
) -> pd.DataFrame:
    """Insert a tail-aligned ``date`` column onto an engine's train outputs frame.

    The surviving baked rows after row-dropping recipe steps are the LAST
    ``len(train_df)`` rows of the original training data, so the dates must be
    tail-sliced (``[-len(train_df):]``), never leading-sliced. If no datetime
    column exists (or the original frame is unavailable) ``train_df`` is
    returned unchanged.

    Parameters
    ----------
    train_df:
        The per-engine train outputs DataFrame (mutated in place: a ``date``
        column is inserted at position 0 if a datetime source exists).
    original_training_data:
        The raw training frame stored in ``fit_data['original_training_data']``.
    column:
        Name of the inserted column (default ``'date'``).

    Returns
    -------
    pd.DataFrame
        ``train_df`` (for chaining); mutated in place.
    """
    dt_col = first_datetime_column(original_training_data)
    if dt_col is None:
        return train_df
    n = len(train_df)
    if n == 0:
        return train_df
    # Tail-slice: surviving baked rows correspond to the LAST n original rows.
    dates = original_training_data[dt_col].values[-n:]  # type: ignore[index]
    if column in train_df.columns:
        train_df[column] = dates
    else:
        train_df.insert(0, column, dates)
    return train_df
