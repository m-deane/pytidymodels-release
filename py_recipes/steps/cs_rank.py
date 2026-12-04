"""Fold-safe per-date cross-sectional percentile rank.

Parity
------
Matches qs-omega ``main/strategy_lab/engine.py`` ``_cross_sectional_rank`` at
``7350089cd82f9da3490eb61881c696f9ee5112c6``:

.. code-block:: python

    df = df.copy()
    df[cols] = df.groupby("date")[cols].rank(pct=True)

That call is pandas' average-tie percentile rank (``method="average"``,
``na_option="keep"``, ``pct=True``): each finite value becomes ``rank / n``
inside its date, in ``(0, 1]``. The upstream docstring's ``[0, 1]`` is that
same transform; the smallest rank in a date is ``1/n``, not 0. Ties share the
average of the ranks they would have occupied. NaN feature values stay NaN
and are left out of ``n``. A missing date key is not a cross-section: pandas
``groupby`` drops those rows, and assigning the rank back fills their ranked
columns with NaN. ``bake`` warns when that happens.

This is not :class:`~py_recipes.steps.discretization.StepPercentile`.
``step_percentile`` learns global breakpoints on the training frame and applies
them to later rows. A cross-sectional rank uses only the rows that share a
date in the frame being baked, and ``prep`` stores no training values.

Fold safety
-----------
Because a row's rank never reads another date, baking a date-blocked
assessment fold matches ranking the full panel and then slicing that fold —
the Strategy Lab order (rank, then walk-forward by date) — as long as every
name for that date is in the bake frame. A bake frame that holds only some of
a date's names ranks that incomplete cross-section; the step does not look up
rows from ``prep``. Pass the full cross-section for each date you want ranked.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, List, Union

import pandas as pd

from py_recipes.selectors import resolve_step_columns

ColumnSpec = Union[None, str, List[str], Callable]


def cross_sectional_rank(
    df: pd.DataFrame, cols: List[str], date_column: str = "date"
) -> pd.DataFrame:
    """Rank ``cols`` within each ``date_column`` value.

    The body is the qs-omega ``_cross_sectional_rank`` implementation, with
    the grouping column taken as an argument (upstream hardcodes ``"date"``).
    """
    out = df.copy()
    if cols:
        out[list(cols)] = out.groupby(date_column)[list(cols)].rank(pct=True)
    return out


def _numeric_columns(data: pd.DataFrame, cols: List[str]) -> List[str]:
    numeric: List[str] = []
    rejected: List[str] = []
    for col in cols:
        if col not in data.columns:
            continue
        if pd.api.types.is_numeric_dtype(data[col]):
            numeric.append(col)
        else:
            rejected.append(col)
    if rejected:
        raise ValueError(
            "step_cs_rank only ranks numeric columns; "
            f"non-numeric column(s) {rejected} were selected."
        )
    return numeric


@dataclass
class StepCsRank:
    """Replace numeric columns with their within-date percentile rank.

    Attributes:
        columns: Columns to rank. ``None`` selects numeric predictors and
            excludes the outcome (no univariate fallback onto the outcome).
        date_column: Column whose values define each cross-section.
            Default ``"date"``, matching qs-omega.
    """

    columns: ColumnSpec = None
    date_column: str = "date"

    def __post_init__(self) -> None:
        if not isinstance(self.date_column, str) or not self.date_column:
            raise ValueError("step_cs_rank date_column must be a non-empty column name")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepCsRank":
        """Record which columns to rank. No training distribution is stored.

        Args:
            data: Training data. Used only to resolve column names.
            training: Unused. The rank is recomputed from each bake frame.
        """
        if self.date_column not in data.columns:
            raise ValueError(
                f"step_cs_rank date_column {self.date_column!r} is not in the data. "
                f"Columns: {list(data.columns)}"
            )

        # In-place rank of the outcome would replace the target with a
        # same-date peer rank. Same rule as step_normalize: do not fall
        # back onto the outcome when it is the only numeric column.
        cols = resolve_step_columns(self.columns, data, allow_univariate_fallback=False)
        if self.date_column in cols:
            cols = [col for col in cols if col != self.date_column]
            warnings.warn(
                f"step_cs_rank does not rank grouping column {self.date_column!r}; "
                "it was removed from the ranked columns.",
                UserWarning,
                stacklevel=2,
            )
        cols = _numeric_columns(data, cols)
        if not cols:
            warnings.warn(
                "step_cs_rank resolved to zero numeric columns and will leave the "
                "frame unchanged. The date column is not ranked, and the outcome "
                "is excluded unless you name it in columns=.",
                UserWarning,
                stacklevel=2,
            )
        return PreparedStepCsRank(columns=list(cols), date_column=self.date_column)


@dataclass
class PreparedStepCsRank:
    """Column list captured at prep. Ranks are computed in :meth:`bake`."""

    columns: List[str]
    date_column: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Rank ``columns`` inside each date of ``data``.

        Uses only rows in ``data``. Training rows are not consulted.
        """
        if self.date_column not in data.columns:
            raise ValueError(
                f"step_cs_rank date_column {self.date_column!r} is not in the bake data. "
                f"Columns: {list(data.columns)}"
            )
        present = [col for col in self.columns if col in data.columns and col != self.date_column]
        if present and data[self.date_column].isna().any():
            warnings.warn(
                f"step_cs_rank date column {self.date_column!r} has missing values. "
                "Those rows are not a cross-section, and their ranked columns become NaN.",
                UserWarning,
                stacklevel=2,
            )
        return cross_sectional_rank(data, present, self.date_column)
