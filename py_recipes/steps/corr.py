"""Unsupervised high-correlation filter, matching recipes::step_corr.

This is not ``step_select_corr``. ``step_corr`` never looks at an outcome.
When two predictors are perfectly redundant it removes the one ordered first,
which is the recipes rule ("the variable ordered first will be removed").
``step_select_corr(outcome, method="multicollinearity")`` instead drops the
predictor with the weaker absolute correlation to the outcome, and on a tie
drops the later column.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_step_columns

_COR_METHODS = ("pearson", "kendall", "spearman")
_COR_USES = (
    "all.obs",
    "complete.obs",
    "pairwise.complete.obs",
    "everything",
    "na.or.complete",
)


def _correlation_matrix(frame: pd.DataFrame, method: str, use: str) -> pd.DataFrame:
    """Correlation matrix. ``use`` follows ``stats::cor``."""
    if use == "pairwise.complete.obs":
        return frame.corr(method=method, min_periods=1)
    if use == "complete.obs":
        cleaned = frame.dropna()
        if len(cleaned) < 2:
            return pd.DataFrame(np.nan, index=frame.columns, columns=frame.columns)
        return cleaned.corr(method=method)
    if use == "na.or.complete":
        if not frame.isna().to_numpy().any():
            return frame.corr(method=method)
        cleaned = frame.dropna()
        if len(cleaned) < 2:
            return pd.DataFrame(np.nan, index=frame.columns, columns=frame.columns)
        return cleaned.corr(method=method)
    if use == "all.obs":
        if frame.isna().to_numpy().any():
            raise ValueError(
                "step_corr use='all.obs' requires no missing values "
                "(stats::cor use='all.obs' errors when any value is missing)"
            )
        return frame.corr(method=method)
    if use == "everything":
        if frame.isna().to_numpy().any():
            return pd.DataFrame(np.nan, index=frame.columns, columns=frame.columns)
        return frame.corr(method=method)
    raise ValueError("use must be one of {0}, got {1!r}".format(", ".join(_COR_USES), use))


def _average_rank(average: np.ndarray) -> np.ndarray:
    """``as.numeric(as.factor(averageCorr))``: ties share a rank, codes start at 1."""
    levels = np.unique(average)
    return np.searchsorted(levels, average) + 1


def corr_removals(
    frame: pd.DataFrame,
    threshold: float,
    method: str = "pearson",
    use: str = "pairwise.complete.obs",
) -> List[str]:
    """Columns ``recipes::corr_filter`` would remove from ``frame``.

    One pass over the strict upper triangle. For each pair whose absolute
    correlation is greater than ``threshold``, drop the column with the
    higher mean absolute correlation. Equal means drop the earlier column.
    A column whose correlations are all missing (a constant, or too many
    gaps) is excluded from the filter and is not removed.
    """
    columns = list(frame.columns)
    if len(columns) <= 1:
        return []
    matrix = _correlation_matrix(frame, method=method, use=use)
    matrix = matrix.reindex(index=columns, columns=columns)
    values = matrix.to_numpy(dtype=float).copy()
    if values.shape != (len(columns), len(columns)):
        raise ValueError("correlation matrix shape does not match the selected columns")

    if np.isnan(values).any():
        all_na = np.all(np.isnan(values), axis=0)
        if int(all_na.sum()) >= len(columns) - 1:
            warnings.warn(
                "Too many correlations are NA; skipping correlation filter.",
                UserWarning,
                stacklevel=2,
            )
            return []
        excluded = int(all_na.sum())
        if excluded:
            values[all_na, :] = 0.0
            values[:, all_na] = 0.0
            warnings.warn(
                "The correlation matrix has missing values. {0} column{1} "
                "excluded from the filter.".format(excluded, "" if excluded == 1 else "s"),
                UserWarning,
                stacklevel=2,
            )
        if np.isnan(values).any():
            warnings.warn(
                "The correlation matrix has sporadic missing values. "
                "Some columns were excluded from the filter.",
                UserWarning,
                stacklevel=2,
            )
            values = np.where(np.isnan(values), 0.0, values)
        np.fill_diagonal(values, 1.0)

    ranks = _average_rank(np.mean(np.abs(values), axis=0))
    removals: List[str] = []
    seen = set()
    n_columns = len(columns)
    for column_index in range(n_columns):
        for row_index in range(column_index):
            if abs(values[row_index, column_index]) <= threshold:
                continue
            if ranks[column_index] > ranks[row_index]:
                chosen = columns[column_index]
            else:
                chosen = columns[row_index]
            if chosen not in seen:
                seen.add(chosen)
                removals.append(chosen)
    return removals


@dataclass
class StepCorr:
    """
    Remove predictors whose absolute correlation exceeds a threshold.

    Unsupervised, matching ``recipes::step_corr``. No outcome argument. The
    columns to drop are learned on the training frame and applied unchanged
    at bake time.

    When a pair exceeds ``threshold``, the column with the larger mean
    absolute correlation is removed. If those means tie — including two
    identical predictors — the earlier column is removed. Constant columns
    are left in place; they are excluded from the correlation analysis.

    For an outcome-aware filter use ``step_select_corr(outcome)``. That step
    can drop the predictor less correlated with the outcome, and on a tie it
    drops the later column. Do not use this step when that is the rule you
    want.

    Attributes:
        columns: Predictors to screen. ``None`` uses numeric predictors and
            leaves the outcome alone. A univariate series falls back to the
            outcome, same as other steps.
        threshold: Drop a pair only when absolute correlation is strictly
            greater than this value. Default 0.9. Must lie in ``[0, 1]``.
        method: ``"pearson"`` (default), ``"spearman"``, or ``"kendall"``.
        use: Passed through to the same choices as ``stats::cor``:
            ``"pairwise.complete.obs"`` (default), ``"complete.obs"``,
            ``"na.or.complete"``, ``"everything"``, ``"all.obs"``.
    """

    is_supervised = False

    columns: Union[None, str, List[str], Callable] = None
    threshold: float = 0.9
    method: str = "pearson"
    use: str = "pairwise.complete.obs"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepCorr":
        """Learn which screened columns to remove.

        Args:
            data: Training data.
            training: Ignored. The filter always uses the frame it is prepped on.

        Returns:
            Prepared step whose ``removals`` list is fixed for bake.
        """
        del training
        if self.method not in _COR_METHODS:
            raise ValueError(
                "method must be one of {0}, got {1!r}".format(", ".join(_COR_METHODS), self.method)
            )
        if self.use not in _COR_USES:
            raise ValueError(
                "use must be one of {0}, got {1!r}".format(", ".join(_COR_USES), self.use)
            )
        try:
            cutoff = float(self.threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "threshold must be a number between 0 and 1, got {0!r}".format(self.threshold)
            ) from exc
        if not 0.0 <= cutoff <= 1.0:
            raise ValueError("threshold must be between 0 and 1, got {0}".format(self.threshold))

        selected = resolve_step_columns(self.columns, data)
        numeric = set(data.select_dtypes(include=[np.number]).columns)
        rejected = [name for name in selected if name not in numeric]
        if rejected:
            raise ValueError(
                "step_corr only accepts numeric columns, got {0}".format(", ".join(rejected))
            )
        removals = corr_removals(
            data.loc[:, selected],
            threshold=cutoff,
            method=self.method,
            use=self.use,
        )
        return PreparedStepCorr(removals=list(removals), screened=list(selected))


@dataclass
class PreparedStepCorr:
    """Fitted unsupervised correlation filter.

    Attributes:
        removals: Column names deleted at bake. Order follows the recipes
            upper-triangle scan.
        screened: Columns that entered the filter. Not all of them are removed.
    """

    is_supervised = False

    removals: List[str]
    screened: Optional[Sequence[str]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Drop the columns chosen at prep. Every other column stays, including the outcome.

        Args:
            data: Frame to filter.

        Returns:
            Frame without ``removals``. Column order of the survivors is unchanged.
        """
        present = [name for name in self.removals if name in data.columns]
        if not present:
            return data.copy()
        return data.drop(columns=present)
