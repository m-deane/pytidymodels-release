"""
Step for removing rows with missing or invalid values

Removes rows that contain NA/NaN or infinite values in specified columns.
Useful after creating lag features or other transformations that introduce NAs.

Empty-bake guard (G2): when ``step_naomit`` removes *every* row (or drops below
``min_rows``), the baked frame is silently empty/degenerate. This is a common, hard-to-spot
corruption in time-series cross-validation: lag/rolling warm-up consumes
``max_lag + rolling_window - 1`` leading rows on each split, so a small assessment fold can be
wiped out entirely. With no guard, metrics are computed on an empty/tiny frame and every
transform variant looks metrically identical. ``bake`` now warns (or raises, with
``error_on_empty=True``) instead of failing silently.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Union
import warnings
import pandas as pd
import numpy as np


@dataclass
class StepNaOmit:
    """
    Remove rows with missing or infinite values.

    Filters out rows containing NA/NaN or infinite values in specified columns or all columns.
    Commonly used after lag features which introduce NaN at the beginning of time series,
    or after transformations that may produce infinite values (e.g., log(0), division by zero).

    Attributes:
        columns: Columns to check for NAs and infinities (None = check all columns).
            Accepts a list of names, a single name, or a selector callable
            (e.g. ``all_numeric_predictors()``).
        min_rows: If > 0, warn when fewer than this many rows survive (degenerate fold guard).
            0 (default) only guards against a fully-empty result.
        error_on_empty: If True, raise ``ValueError`` instead of warning when bake removes
            every row. Use in pipelines that must fail loudly on an empty fold.

    Examples:
        >>> # Remove rows with any NA or infinite values
        >>> step = StepNaOmit()
        >>>
        >>> # Remove rows with NA/Inf in specific columns
        >>> step = StepNaOmit(columns=['value_lag_1', 'value_lag_7'])
        >>>
        >>> # Guard a CV assessment fold against lag/rolling warm-up wiping it out
        >>> step = StepNaOmit(min_rows=12, error_on_empty=True)
    """

    columns: Union[None, str, List[str], Callable] = None
    min_rows: int = 0
    error_on_empty: bool = False

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepNaOmit":
        """
        Store column information (no fitting needed).

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepNaOmit with column names
        """
        from py_recipes.selectors import resolve_selector

        # None keeps the historical "check every column" semantics (including the
        # outcome). Explicit selectors / names go through resolve_selector so
        # callables like all_numeric_predictors() work (ultrareview REC-SELECTOR).
        if self.columns is None:
            cols = data.columns.tolist()
        else:
            cols = resolve_selector(self.columns, data)

        return PreparedStepNaOmit(
            columns=cols,
            min_rows=self.min_rows,
            error_on_empty=self.error_on_empty,
        )


@dataclass
class PreparedStepNaOmit:
    """
    Fitted naomit step.

    Attributes:
        columns: Columns to check for missing or infinite values
        min_rows: Warn when fewer than this many rows survive (0 = empty-only guard)
        error_on_empty: Raise instead of warn when bake removes every row
    """

    columns: List[str]
    min_rows: int = 0
    error_on_empty: bool = False

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove rows with missing or infinite values.

        Args:
            data: Data to transform

        Returns:
            DataFrame with rows containing NAs or infinities removed

        Raises:
            ValueError: If ``error_on_empty`` is True and every row is removed.
        """
        result = data.copy()
        n_before = len(result)

        # Get columns that exist in the current data
        cols_to_check = [col for col in self.columns if col in result.columns]

        if cols_to_check:
            # Remove rows with any NA in the specified columns
            result = result.dropna(subset=cols_to_check)

            # Remove rows with any infinite values in the specified columns
            # Check only numeric columns (infinity doesn't apply to non-numeric)
            numeric_cols = [
                col for col in cols_to_check if pd.api.types.is_numeric_dtype(result[col])
            ]
            if numeric_cols:
                # Create mask for rows with any infinity
                inf_mask = _any_inf_rows(result, numeric_cols)
                result = result[~inf_mask]

        self._guard_rows(n_before, len(result), cols_to_check)
        return result

    def _guard_rows(self, n_before: int, n_after: int, cols_to_check: List[str]) -> None:
        """Surface an empty/degenerate baked frame instead of failing silently (G2)."""
        # Nothing to guard if the input was already empty (not caused by this step).
        if n_before == 0:
            return

        if n_after == 0:
            msg = (
                f"step_naomit removed all {n_before} rows — the baked frame is now EMPTY. "
                "This usually means lag/rolling warm-up NaNs (max_lag + rolling_window - 1 rows) "
                "exceed the size of the data slice — common in small CV assessment folds — "
                "which silently corrupts fitting/metrics and makes transform variants look "
                "metrically identical. Reduce lag/window sizes, lengthen the assessment window, "
                "or fit on the full panel. "
                f"Columns checked for NA/Inf: {cols_to_check or 'all columns'}."
            )
            if self.error_on_empty:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
            return

        if self.min_rows > 0 and n_after < self.min_rows:
            warnings.warn(
                f"step_naomit left only {n_after} row(s) (< min_rows={self.min_rows}); "
                f"removed {n_before - n_after} of {n_before}. Such a small frame yields "
                "unstable/degenerate metrics — likely lag/rolling warm-up consuming a short "
                "data slice. Reduce lag/window sizes or lengthen the window.",
                UserWarning,
                stacklevel=3,
            )


def _any_inf_rows(frame: pd.DataFrame, numeric_cols: List[str]) -> pd.Series:
    """Boolean Series, True where any of ``numeric_cols`` holds +/-inf.

    Plain numpy float columns are checked in one ``np.isinf`` over a 2-D array.
    Anything else (duplicate names, integer, bool or extension dtypes) keeps the
    per-column check. Both give the same mask.
    """
    if frame.columns.is_unique and all(
        isinstance(dtype, np.dtype) and dtype.kind == "f"
        for dtype in frame.dtypes.loc[numeric_cols]
    ):
        hits = np.isinf(frame[numeric_cols].to_numpy()).any(axis=1)
        return pd.Series(hits, index=frame.index)
    return frame[numeric_cols].apply(lambda col: np.isinf(col)).any(axis=1)
