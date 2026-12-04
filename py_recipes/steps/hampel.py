"""Hampel filter (rolling-MAD despiker) recipe step.

The Hampel filter flags a point as an anomaly when it lies more than
``n_sigmas`` scaled-MADs from the local rolling median:

    |x_t - median_t| > n_sigmas * 1.4826 * MAD_t

where ``MAD_t = median(|x - median|)`` over the same window and ``1.4826`` makes
the MAD a consistent estimator of the standard deviation for Gaussian data. It
is a robust, purely local despiker — no global parameters are learned on
training data — and complements :class:`~py_recipes.steps.outlier.StepOutlier`
(global IQR/zscore/model detectors) and ``step_clean_anomalies`` (seasonal
decomposition).

Leakage: the default ``center=False`` uses a *trailing* window (current + prior
points only), so each row's verdict never depends on future observations and the
step is safe inside a forecasting pipeline. ``center=True`` centers the window on
each point (uses future points) and is intended for offline EDA only.
"""

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_step_columns
from py_recipes.steps._panel_mixin import grouped_transform, resolve_step_columns_excluding_group
from py_recipes.steps.timeseries import _warn_if_unsorted

_HAMPEL_STRATEGIES = {"flag", "impute", "cap"}

# Scale factor making the MAD a consistent estimator of sigma for Gaussian data.
_MAD_SCALE = 1.4826


def _rolling_mad(s: pd.Series, window: int, center: bool, min_periods: int) -> pd.Series:
    """Rolling median absolute deviation about the window median (NaN-aware)."""

    def _mad(w):
        med = np.nanmedian(w)
        return np.nanmedian(np.abs(w - med))

    return s.rolling(window, center=center, min_periods=min_periods).apply(_mad, raw=True)


@dataclass
class StepHampel:
    """Detect/treat spikes with a rolling-median + scaled-MAD (Hampel) filter.

    Attributes:
        columns: Columns to filter (None -> all_numeric_predictors()).
        window: Rolling window length (>= 3).
        n_sigmas: Number of scaled-MADs beyond the local median that marks an
            anomaly (default 3.0).
        strategy: 'flag' (add a 0/1 indicator column ``f"{col}{suffix}"``, source
            unchanged), 'impute' (replace flagged points with the rolling
            median), or 'cap' (clip flagged points to the nearest bound).
        center: If False (default) use a trailing, leak-safe window; if True
            center the window on each point (uses future points — EDA only).
        suffix: Indicator-column suffix used by the 'flag' strategy.
        group_by: Optional panel/group id column(s); the window resets per group.
    """

    columns: Union[None, str, List[str]] = None
    window: int = 7
    n_sigmas: float = 3.0
    strategy: str = "flag"
    center: bool = False
    suffix: str = "_hampel_outlier"
    group_by: Optional[Union[str, List[str]]] = None

    def __post_init__(self):
        if self.strategy not in _HAMPEL_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(_HAMPEL_STRATEGIES)}; " f"got {self.strategy!r}"
            )
        if self.window < 3:
            raise ValueError("window must be at least 3")
        if self.n_sigmas <= 0:
            raise ValueError("n_sigmas must be positive")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepHampel":
        _warn_if_unsorted(data, "step_hampel", self.group_by)
        # Excludes the group_by identifier column(s) from the DEFAULT
        # selection -- they identify series, they are not signals to despike.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)
        return PreparedStepHampel(
            columns=cols,
            window=self.window,
            n_sigmas=self.n_sigmas,
            strategy=self.strategy,
            center=self.center,
            suffix=self.suffix,
            group_by=self.group_by,
        )


@dataclass
class PreparedStepHampel:
    """Fitted Hampel filter step."""

    columns: List[str]
    window: int
    n_sigmas: float
    strategy: str
    center: bool
    suffix: str
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()
        min_periods = self.window  # require a full window before judging a point

        def _op(s: pd.Series) -> pd.Series:
            med = s.rolling(self.window, center=self.center, min_periods=min_periods).median()
            mad = _rolling_mad(s, self.window, self.center, min_periods)
            thresh = self.n_sigmas * _MAD_SCALE * mad
            # NaN bounds (incomplete window) -> comparison is False -> not flagged
            mask = (s - med).abs() > thresh

            if self.strategy == "flag":
                return mask.astype("int64")
            if self.strategy == "impute":
                return s.where(~mask, med)
            # 'cap': clip flagged points to [med - thresh, med + thresh]
            lower = med - thresh
            upper = med + thresh
            return s.where(~mask, s.clip(lower=lower, upper=upper))

        new_cols = {}
        for col in self.columns:
            if col not in result.columns:
                continue
            transformed = grouped_transform(result, col, _op, self.group_by)
            if self.strategy == "flag":
                new_cols[f"{col}{self.suffix}"] = transformed
            else:
                result[col] = transformed

        if new_cols:
            new_df = pd.DataFrame(new_cols, index=result.index)
            result = pd.concat([result, new_df], axis=1)

        return result
