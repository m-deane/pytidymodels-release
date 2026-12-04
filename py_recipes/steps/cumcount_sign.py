"""Consecutive same-sign run-length (streak) feature step.

For each target column, :class:`StepCumcountSign` emits a running count of how
many consecutive observations (including the current one) share the same sign,
resetting the counter at every sign flip. This is the classic "up/down streak
length" feature (e.g. number of consecutive up-days in finance).

The scan is strictly causal — each row's value depends only on the current and
prior rows — so the feature is leak-safe by construction. On stacked panel data
pass ``group_by`` so the counter resets at each series boundary. Like the other
windowed time-series steps (``step_lag`` etc.) this assumes the input is sorted
in time order and warns via :func:`_warn_if_unsorted` otherwise; there is
deliberately no ``date_column`` argument (CC-3: the whole TS family shares the
sorted-input convention).
"""

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_step_columns
from py_recipes.steps._panel_mixin import grouped_transform, resolve_step_columns_excluding_group
from py_recipes.steps.timeseries import _warn_if_unsorted

_ZERO_HANDLING = {"own_sign", "carry", "reset"}
_NAN_HANDLING = {"skip", "reset"}


def _sign_series(s: pd.Series, zero_handling: str) -> pd.Series:
    """Map values to effective sign codes (+1 / -1 / 0); NaN preserved.

    With ``zero_handling='carry'`` zeros inherit the previous non-zero sign
    (leading zeros stay 0). For ``'own_sign'`` and ``'reset'`` a zero keeps its
    own 0 code here; ``'reset'`` is realized in the run scan (a 0 forces a
    reset).
    """
    sign = np.sign(s)  # -1, 0, +1; NaN stays NaN
    if zero_handling == "carry":
        original_na = sign.isna()
        sign = sign.replace(0, np.nan).ffill().fillna(0)
        # Restore genuine source NaNs that the carry-fill above also filled in
        # (it can't tell a real zero-turned-NaN apart from an already-NaN row),
        # so `nan_handling` in _run_length still sees them.
        sign[original_na] = np.nan
    return sign


def _run_length(
    sign: pd.Series,
    *,
    zero_handling: str,
    nan_handling: str,
    start_at: int,
) -> pd.Series:
    """Causal forward scan returning the consecutive same-sign run length.

    With ``nan_handling='skip'`` NaN rows emit NaN and leave the run state
    untouched; with ``'reset'`` a NaN resets the run.
    """
    out = pd.Series(np.nan, index=sign.index, dtype="float64")
    prev_sign = None
    run = start_at
    for idx, val in sign.items():
        if pd.isna(val):
            if nan_handling == "reset":
                prev_sign = None
                run = start_at
            # 'skip': leave out[idx] = NaN, keep prev_sign/run unchanged
            continue
        if zero_handling == "reset" and val == 0:
            prev_sign = 0
            run = start_at
        elif prev_sign is None or val != prev_sign:
            prev_sign = val
            run = start_at
        else:
            run += 1
        out.at[idx] = run
    return out


@dataclass
class StepCumcountSign:
    """Consecutive same-sign run length per column.

    Attributes:
        columns: Columns to scan (None -> all_numeric_predictors(), per the
            2026-06-04 default-selector policy).
        zero_handling: How zeros count — 'own_sign' (0 is its own sign code),
            'carry' (0 inherits the previous non-zero sign), or 'reset' (a 0
            resets the streak).
        nan_handling: 'skip' (NaN rows emit NaN, run state preserved) or 'reset'
            (a NaN resets the streak).
        start_at: Value for the first observation of a run — 1 (1-indexed streak
            length) or 0 (count of prior confirmations).
        group_by: Optional panel/group id column(s); the counter resets per
            group so streaks never carry across series.
        suffix: Output column suffix; output column is ``f"{col}{suffix}"``.
        keep_original: If False, drop the source columns after creating the runs.
    """

    columns: Union[None, str, List[str]] = None
    zero_handling: str = "own_sign"
    nan_handling: str = "skip"
    start_at: int = 1
    group_by: Optional[Union[str, List[str]]] = None
    suffix: str = "_signrun"
    keep_original: bool = True

    def __post_init__(self):
        if self.zero_handling not in _ZERO_HANDLING:
            raise ValueError(
                f"zero_handling must be one of {sorted(_ZERO_HANDLING)}; "
                f"got {self.zero_handling!r}"
            )
        if self.nan_handling not in _NAN_HANDLING:
            raise ValueError(
                f"nan_handling must be one of {sorted(_NAN_HANDLING)}; "
                f"got {self.nan_handling!r}"
            )
        if self.start_at not in (0, 1):
            raise ValueError(f"start_at must be 0 or 1; got {self.start_at!r}")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepCumcountSign":
        _warn_if_unsorted(data, "step_cumcount_sign", self.group_by)
        # Excludes the group_by identifier column(s) from the DEFAULT
        # selection -- they identify series, they are not signals to scan
        # for sign-run streaks.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)
        return PreparedStepCumcountSign(
            columns=cols,
            zero_handling=self.zero_handling,
            nan_handling=self.nan_handling,
            start_at=self.start_at,
            group_by=self.group_by,
            suffix=self.suffix,
            keep_original=self.keep_original,
        )


@dataclass
class PreparedStepCumcountSign:
    """Fitted consecutive same-sign run-length step."""

    columns: List[str]
    zero_handling: str
    nan_handling: str
    start_at: int
    group_by: Optional[Union[str, List[str]]]
    suffix: str
    keep_original: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        result = data.copy()

        def _op(s: pd.Series) -> pd.Series:
            return _run_length(
                _sign_series(s, self.zero_handling),
                zero_handling=self.zero_handling,
                nan_handling=self.nan_handling,
                start_at=self.start_at,
            )

        new_cols = {}
        for col in self.columns:
            if col in result.columns:
                new_cols[f"{col}{self.suffix}"] = grouped_transform(result, col, _op, self.group_by)

        if new_cols:
            new_df = pd.DataFrame(new_cols, index=result.index)
            result = pd.concat([result, new_df], axis=1)

        if not self.keep_original:
            drop = [c for c in self.columns if c in result.columns]
            if drop:
                result = result.drop(columns=drop)

        return result
