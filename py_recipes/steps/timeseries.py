"""
Time series preprocessing steps

Provides lag features, differencing, percent changes, and rolling statistics.
"""

from dataclasses import dataclass
from typing import List, Optional, Union, Callable, ClassVar, FrozenSet
import warnings
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)
from py_recipes.steps._panel_mixin import (
    _normalize_group_by,
    grouped_transform,
    resolve_step_columns_excluding_group,
)


def _sort_key(data: pd.DataFrame):
    """Return ``(key, label)`` for the time-ordering key the sort check uses.

    Same precedence as the ungrouped check: a DatetimeIndex, else the first
    datetime column, else a numeric index.  ``(None, None)`` when there is no
    usable key.
    """
    if isinstance(data.index, pd.DatetimeIndex):
        return pd.Series(data.index, index=data.index), "Data index"
    dt_cols = [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]
    if dt_cols:
        return data[dt_cols[0]], f"Datetime column '{dt_cols[0]}'"
    if pd.api.types.is_any_real_numeric_dtype(data.index):
        return pd.Series(data.index, index=data.index), "Numeric index"
    return None, None


def _warn_if_unsorted_within_groups(data: pd.DataFrame, step_name: str, groups: List[str]) -> None:
    """Per-group sort check for grouped (``group_by=``) windowed steps.

    A grouped step computes its window inside each series, so a panel sorted
    by series and then date is correct even though the pooled date column is
    not monotonic.  Warn only when the time key decreases WITHIN a group, and
    name the (first) offending group.
    """
    key, label = _sort_key(data)
    if key is None:
        return
    key = pd.Series(np.asarray(key), index=pd.RangeIndex(len(data)))
    group_keys = [pd.Series(np.asarray(data[g]), index=key.index) for g in groups]
    ok = key.groupby(group_keys, sort=False, dropna=False).apply(
        lambda s: s.is_monotonic_increasing
    )
    bad = ok.index[~ok.astype(bool).to_numpy()]
    if len(bad) == 0:
        return
    first = bad[0]
    if len(groups) == 1:
        group_label = f"{groups[0]}={first!r}"
    else:
        group_label = ", ".join(f"{g}={v!r}" for g, v in zip(groups, first))
    warnings.warn(
        f"[{step_name}] {label} is not monotonically increasing within group "
        f"{group_label} ({len(bad)} of {len(ok)} groups affected).  Grouped "
        "windowed time-series steps assume each series is sorted in time; "
        f"results may be incorrect.  Consider sorting by {groups} and then "
        "time before prepping the recipe.",
        UserWarning,
        stacklevel=5,
    )


def _warn_if_unsorted(
    data: pd.DataFrame,
    step_name: str,
    group_by: Optional[Union[str, List[str]]] = None,
) -> None:
    """Emit a UserWarning if the DataFrame index or first datetime column is
    not monotonically increasing.  Windowed steps (lag, rolling, diff, etc.)
    assume temporally sorted input; unsorted data silently produces wrong
    results.

    With ``group_by`` set (and its columns present), the check runs within
    each group instead: a panel sorted by series then date does not warn,
    and the warning names a group whose time key decreases.
    """
    groups = _normalize_group_by(group_by)
    if groups is not None and all(g in data.columns for g in groups):
        _warn_if_unsorted_within_groups(data, step_name, groups)
        return

    # 1. Check DatetimeIndex
    if isinstance(data.index, pd.DatetimeIndex):
        if not data.index.is_monotonic_increasing:
            warnings.warn(
                f"[{step_name}] Data index is a DatetimeIndex but is not "
                "monotonically increasing.  Windowed time-series steps assume "
                "sorted input; results may be incorrect.  Consider calling "
                "`.sort_index()` before prepping the recipe.",
                UserWarning,
                stacklevel=4,
            )
        return

    # 2. Fall back to the first datetime column (if any)
    dt_cols = [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]
    if dt_cols:
        col = dt_cols[0]
        if not data[col].is_monotonic_increasing:
            warnings.warn(
                f"[{step_name}] Datetime column '{col}' is not monotonically "
                "increasing.  Windowed time-series steps assume sorted input; "
                "results may be incorrect.  Consider sorting by this column "
                "before prepping the recipe.",
                UserWarning,
                stacklevel=4,
            )
        return

    # 3. Numeric (RangeIndex / Int64Index) — check monotonicity
    if pd.api.types.is_any_real_numeric_dtype(data.index):
        if not data.index.is_monotonic_increasing:
            warnings.warn(
                f"[{step_name}] Numeric index is not monotonically increasing.  "
                "Windowed time-series steps assume sorted input; results may be "
                "incorrect.",
                UserWarning,
                stacklevel=4,
            )


@dataclass
class StepLag:
    """
    Create lag features for time series data.

    Creates lagged versions of specified columns to capture temporal patterns.

    Attributes:
        columns: Columns to create lags for (selector function, column names, or None for all_numeric_predictors())
        lags: List of lag periods (e.g., [1, 2, 7] for 1-day, 2-day, 7-day lags)
        group_by: Optional panel/group identifier column(s). When given, lags
            are computed within each group so the window resets at each series
            boundary (no cross-series leakage on stacked panel data). Default
            None reproduces the original single-series behavior exactly.
        apply_at_inference: Default True (strict, current behavior): a column
            present at prep() time but missing at bake() time raises
            ValueError (F-021). Set False to opt into graceful degradation --
            when a required column is missing at bake() time, this step's
            output columns for that source column are filled with NaN instead
            of raising, so the rest of the pipeline keeps running (matches
            §4.4 "Apply at inference = False": a covariate genuinely missing
            at prediction time degrades gracefully rather than crashing the
            pipeline). NaN-fill (not drop) keeps the produced columns'
            schema stable for anything downstream expecting a fixed column set.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    lags: List[int] = None
    group_by: Optional[Union[str, List[str]]] = None
    apply_at_inference: bool = True

    def __post_init__(self):
        if self.lags is None:
            self.lags = [1]

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepLag":
        """
        Prepare lag step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepLag ready to create lag features
        """
        _warn_if_unsorted(data, "step_lag", self.group_by)

        # Use resolve_selector for consistent column selection. Excludes the
        # group_by identifier column(s) from the DEFAULT selection -- they
        # identify series, they are not signals to lag.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)

        return PreparedStepLag(
            columns=cols,
            lags=self.lags,
            group_by=self.group_by,
            apply_at_inference=self.apply_at_inference,
        )


@dataclass
class PreparedStepLag:
    """
    Fitted lag step.

    Attributes:
        columns: Columns to lag
        lags: Lag periods
        group_by: Panel/group identifier column(s), or None for single series
        apply_at_inference: See ``StepLag.apply_at_inference``.
    """

    columns: List[str]
    lags: List[int]
    group_by: Optional[Union[str, List[str]]] = None
    apply_at_inference: bool = True

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply lag transformation to new data.

        Args:
            data: Data to transform

        Returns:
            DataFrame with lag features added
        """
        # F-021: prep() recorded that this step applies to self.columns. If
        # any are missing at bake/forge time we must NOT silently skip them --
        # that creates a strict-prep / silent-bake asymmetry and train/serve
        # skew. Fail loudly instead, UNLESS the step opted into graceful
        # degradation via apply_at_inference=False (§4.4).
        missing = [c for c in self.columns if c not in data.columns]
        if missing and not self.apply_at_inference:
            pass
        elif missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_lag was prepared with these columns present; they must "
                f"also be present when applying the recipe to new data. Pass "
                f"apply_at_inference=False to step_lag() to degrade "
                f"gracefully (NaN-fill) instead of raising."
            )

        # Build all lag columns at once to avoid DataFrame fragmentation
        lag_cols = {}
        for col in self.columns:
            for lag in self.lags:
                lag_col_name = f"{col}_lag_{lag}"
                if col in data.columns:
                    lag_cols[lag_col_name] = grouped_transform(
                        data, col, lambda s, _lag=lag: s.shift(_lag), self.group_by
                    )
                else:
                    # apply_at_inference=False and the source column is
                    # missing at bake time: NaN-fill instead of raising.
                    lag_cols[lag_col_name] = pd.Series(np.nan, index=data.index)

        if lag_cols:
            lag_df = pd.DataFrame(lag_cols, index=data.index)
            return pd.concat([data, lag_df], axis=1)

        return data.copy()


@dataclass
class StepDiff:
    """
    Create differenced features.

    Computes differences between consecutive observations to make
    time series stationary.

    Attributes:
        columns: Columns to difference (selector function, column names, or None for all_numeric_predictors())
        lag: Period for differencing (default 1)
        differences: Number of times to difference (default 1)
        group_by: Optional panel/group identifier column(s). When given,
            differencing is computed within each group so the window resets at
            each series boundary (no cross-series leakage on stacked panel
            data). Default None reproduces the original behavior exactly.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    lag: int = 1
    differences: int = 1
    group_by: Optional[Union[str, List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepDiff":
        """
        Prepare differencing step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepDiff ready to difference data
        """
        _warn_if_unsorted(data, "step_diff", self.group_by)

        # FIX-2 (F-078): default to predictors-only so the OUTCOME is not
        # differenced (that would leak the target). Explicit columns still honored.
        cols = resolve_step_columns(self.columns, data)

        return PreparedStepDiff(
            columns=cols, lag=self.lag, differences=self.differences, group_by=self.group_by
        )


@dataclass
class PreparedStepDiff:
    """
    Fitted differencing step.

    Attributes:
        columns: Columns to difference
        lag: Differencing lag
        differences: Number of differences
        group_by: Panel/group identifier column(s), or None for single series
    """

    columns: List[str]
    lag: int
    differences: int
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply differencing to new data.

        Args:
            data: Data to transform

        Returns:
            DataFrame with differenced columns
        """
        # Build all diff columns at once to avoid DataFrame fragmentation
        diff_cols = {}

        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time.
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_diff was prepared with these columns present; they must "
                f"also be present when applying the recipe to new data."
            )

        def _diff_op(series: pd.Series) -> pd.Series:
            out = series
            for _ in range(self.differences):
                out = out.diff(periods=self.lag)
            return out

        for col in self.columns:
            if col in data.columns:
                # Apply the full (possibly multi-order) diff within each group so
                # boundary rows reset per series.
                diff_col = grouped_transform(data, col, _diff_op, self.group_by)

                # Include "lag" in column name for clarity
                if self.differences == 1:
                    diff_col_name = f"{col}_diff_lag_{self.lag}"
                else:
                    diff_col_name = f"{col}_diff_lag_{self.lag}_order_{self.differences}"
                diff_cols[diff_col_name] = diff_col

        if diff_cols:
            diff_df = pd.DataFrame(diff_cols, index=data.index)
            return pd.concat([data, diff_df], axis=1)

        return data.copy()


@dataclass
class StepPctChange:
    """
    Create percent change features.

    Computes percentage changes between consecutive observations.

    Attributes:
        columns: Columns to compute percent changes for (selector function, column names, or None for all_numeric_predictors())
        periods: Number of periods for change calculation (default 1)
        group_by: Optional panel/group identifier column(s). When given,
            percent change is computed within each group so the window resets
            at each series boundary (no cross-series leakage on stacked panel
            data). Default None reproduces the original behavior exactly.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    periods: int = 1
    group_by: Optional[Union[str, List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepPctChange":
        """
        Prepare percent change step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepPctChange ready to compute percent changes
        """
        _warn_if_unsorted(data, "step_pct_change", self.group_by)

        # FIX-2 (F-078): default to predictors-only so the OUTCOME is not
        # transformed (that would leak the target). Explicit columns still honored.
        cols = resolve_step_columns(self.columns, data)

        return PreparedStepPctChange(columns=cols, periods=self.periods, group_by=self.group_by)


@dataclass
class PreparedStepPctChange:
    """
    Fitted percent change step.

    Attributes:
        columns: Columns to transform
        periods: Periods for calculation
        group_by: Panel/group identifier column(s), or None for single series
    """

    columns: List[str]
    periods: int
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply percent change transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with percent change features
        """
        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time.
        missing = [c for c in self.columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_pct_change was prepared with these columns present; "
                f"they must also be present when applying the recipe to new data."
            )

        # Build all pct_change columns at once to avoid DataFrame fragmentation
        pct_cols = {}
        for col in self.columns:
            if col in data.columns:
                pct_col_name = f"{col}_pct_change_{self.periods}"
                pct_cols[pct_col_name] = grouped_transform(
                    data,
                    col,
                    lambda s: s.pct_change(periods=self.periods),
                    self.group_by,
                )

        if pct_cols:
            pct_df = pd.DataFrame(pct_cols, index=data.index)
            return pd.concat([data, pct_df], axis=1)

        return data.copy()


@dataclass
class StepRolling:
    """
    Create rolling window statistics.

    Computes statistics over rolling windows (mean, std, min, max, sum).

    Attributes:
        columns: Columns to compute rolling stats for (selector function, column names, or None for all_numeric_predictors())
        window: Size of rolling window (int) or list of window sizes (e.g., [3, 6, 12])
        stats: Statistics to compute (mean, std, min, max, sum)
        closed: Which side of interval to close ('left', 'right', 'both', 'neither').
            Default 'left' excludes current observation to prevent data leakage.
            - 'left': Exclude current row (default, recommended for forecasting)
            - 'right': Exclude first row in window
            - 'both': Include all rows in window
            - 'neither': Exclude both endpoints
        group_by: Optional panel/group identifier column(s). When given, rolling
            statistics are computed within each group so the window resets at
            each series boundary (no cross-series leakage on stacked panel
            data). The leakage-safety logic (closed='left'/shift(1)) is applied
            within each group. Default None reproduces the original behavior
            exactly.
        apply_at_inference: Default True (strict, current behavior): a column
            present at prep() time but missing at bake() time raises
            ValueError (F-021). Set False to opt into graceful degradation --
            when a required column is missing at bake() time, this step's
            output columns for that source column are filled with NaN instead
            of raising, so the rest of the pipeline keeps running (matches
            §4.4 "Apply at inference = False": a covariate genuinely missing
            at prediction time degrades gracefully rather than crashing the
            pipeline). NaN-fill (not drop) keeps the produced columns'
            schema stable for anything downstream expecting a fixed column set.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    window: Union[int, List[int]] = 1
    stats: List[str] = None
    closed: str = "left"
    group_by: Optional[Union[str, List[str]]] = None
    apply_at_inference: bool = True

    def __post_init__(self):
        if self.stats is None:
            self.stats = ["mean"]
        # Normalize window to list of integers
        if self.window is None:
            self.windows = [1]
        elif isinstance(self.window, (list, tuple)):
            self.windows = [int(w) for w in self.window]
        else:
            self.windows = [int(self.window)]
        # Validate closed parameter
        valid_closed = ("left", "right", "both", "neither")
        if self.closed not in valid_closed:
            raise ValueError(f"closed must be one of {valid_closed}, got '{self.closed}'")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepRolling":
        """
        Prepare rolling window step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepRolling ready to compute rolling stats
        """
        _warn_if_unsorted(data, "step_rolling", self.group_by)

        # F-020: validate the requested stats up front so a typo in a tuning
        # grid fails fast at prep() rather than silently producing no column
        # (the bake() loop only knows how to compute the supported stats and
        # would otherwise skip an unknown stat without warning).
        invalid_stats = [s for s in self.stats if s not in PreparedStepRolling.SUPPORTED_STATS]
        if invalid_stats:
            raise ValueError(
                f"Unsupported rolling stat(s): {invalid_stats}. "
                f"Supported stats: {sorted(PreparedStepRolling.SUPPORTED_STATS)}"
            )

        # Use resolve_selector for consistent column selection. Excludes the
        # group_by identifier column(s) from the DEFAULT selection -- they
        # identify series, they are not signals to compute rolling stats on.
        cols = resolve_step_columns_excluding_group(self.columns, data, self.group_by)

        return PreparedStepRolling(
            columns=cols,
            windows=self.windows,
            stats=self.stats,
            closed=self.closed,
            group_by=self.group_by,
            apply_at_inference=self.apply_at_inference,
        )


@dataclass
class PreparedStepRolling:
    """
    Fitted rolling window step.

    Attributes:
        columns: Columns to transform
        windows: List of window sizes
        stats: Statistics to compute
        closed: Which side of interval to close
        group_by: Panel/group identifier column(s), or None for single series
        apply_at_inference: See ``StepRolling.apply_at_inference``.
    """

    # F-020: single source of truth for the rolling statistics bake() can
    # compute. Validation in StepRolling.prep() references this set so an
    # unknown stat raises instead of being silently dropped.
    SUPPORTED_STATS: ClassVar[FrozenSet[str]] = frozenset({"mean", "std", "min", "max", "sum"})

    columns: List[str]
    windows: List[int]
    stats: List[str]
    closed: str = "left"
    group_by: Optional[Union[str, List[str]]] = None
    apply_at_inference: bool = True

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply rolling window statistics.

        Args:
            data: Data to transform

        Returns:
            DataFrame with rolling statistics
        """
        # F-021: fail loudly instead of silently skipping a column that was
        # present at prep() but is missing at bake/forge time, UNLESS the
        # step opted into graceful degradation via apply_at_inference=False
        # (§4.4).
        missing = [c for c in self.columns if c not in data.columns]
        if missing and not self.apply_at_inference:
            pass
        elif missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_rolling was prepared with these columns present; they "
                f"must also be present when applying the recipe to new data. "
                f"Pass apply_at_inference=False to step_rolling() to degrade "
                f"gracefully (NaN-fill) instead of raising."
            )

        # Build all rolling columns at once to avoid DataFrame fragmentation
        rolling_cols = {}

        # Determine if we need explicit shift for data leakage prevention.
        # pandas rolling closed='left' only works with time-based (offset) windows,
        # not integer windows. For integer windows with closed='left', we compute
        # the standard rolling (closed='right') and then shift by 1 to exclude
        # the current observation -- same approach as StepExpanding.
        use_shift = self.closed == "left" and all(isinstance(w, int) for w in self.windows)

        def _make_op(window, stat):
            """Build a per-series rolling op so the window resets per group.

            The leakage-safety shift(1) (for integer window + closed='left') is
            applied WITHIN each group when group_by is set, because the closure
            operates on each group's Series independently.
            """

            def _op(series: pd.Series) -> pd.Series:
                if use_shift:
                    # Integer window + closed='left': standard rolling then shift
                    rolling = series.rolling(window=window)
                else:
                    rolling = series.rolling(window=window, closed=self.closed)

                if stat == "mean":
                    result = rolling.mean()
                elif stat == "std":
                    result = rolling.std()
                elif stat == "min":
                    result = rolling.min()
                elif stat == "max":
                    result = rolling.max()
                elif stat == "sum":
                    result = rolling.sum()
                else:
                    return None

                if use_shift:
                    result = result.shift(1)
                return result

            return _op

        for col in self.columns:
            col_present = col in data.columns
            for window in self.windows:
                for stat in self.stats:
                    if stat not in self.SUPPORTED_STATS:
                        continue
                    stat_col_name = f"{col}_rolling_{window}_{stat}"
                    if col_present:
                        rolling_cols[stat_col_name] = grouped_transform(
                            data, col, _make_op(window, stat), self.group_by
                        )
                    else:
                        # apply_at_inference=False and the source column is
                        # missing at bake time: NaN-fill instead of raising.
                        rolling_cols[stat_col_name] = pd.Series(np.nan, index=data.index)

        if rolling_cols:
            rolling_df = pd.DataFrame(rolling_cols, index=data.index)
            return pd.concat([data, rolling_df], axis=1)

        return data.copy()


@dataclass
class StepDate:
    """
    Extract date/time features from datetime columns.

    Creates features like year, month, day, dayofweek, quarter, etc.

    Attributes:
        column: Datetime column to extract features from
        features: List of features to extract (year, month, day, dayofweek, quarter, etc.)
        keep_original_date: Whether to keep the original date column (default: False)
    """

    column: str
    features: List[str] = None
    keep_original_date: bool = False

    _VALID_FEATURES = frozenset(
        {
            "year",
            "month",
            "day",
            "dayofweek",
            "dayofyear",
            "quarter",
            "week",
            "hour",
            "minute",
            "is_weekend",
            "is_month_start",
            "is_month_end",
            "is_quarter_start",
            "is_quarter_end",
            "is_year_start",
            "is_year_end",
        }
    )

    def __post_init__(self):
        if self.features is None:
            self.features = ["year", "month", "day", "dayofweek"]
        # A bare string (e.g. a caller passing a preset token like "all"
        # instead of a list) would otherwise be iterated CHARACTER BY
        # CHARACTER in bake() — no character matches a real feature name, so
        # zero columns are silently created and the date column is dropped.
        # Fail loudly instead of producing an empty, silently-broken recipe.
        if isinstance(self.features, str):
            raise TypeError(
                f"step_date: `features` must be a list of feature names, got the "
                f"string {self.features!r}. Did you mean features=[{self.features!r}]? "
                f"Valid names: {sorted(self._VALID_FEATURES)}"
            )
        unknown = [f for f in self.features if f not in self._VALID_FEATURES]
        if unknown:
            raise ValueError(
                f"step_date: unknown feature name(s) {unknown}. "
                f"Valid names: {sorted(self._VALID_FEATURES)}"
            )

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepDate":
        """
        Prepare date feature extraction.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepDate ready to extract date features
        """
        if self.column not in data.columns:
            raise ValueError(f"Column '{self.column}' not found in data")

        return PreparedStepDate(
            column=self.column, features=self.features, keep_original_date=self.keep_original_date
        )


@dataclass
class PreparedStepDate:
    """
    Fitted date extraction step.

    Attributes:
        column: Source datetime column
        features: Features to extract
        keep_original_date: Whether to keep the original date column
    """

    column: str
    features: List[str]
    keep_original_date: bool = False

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract date features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with date features
        """
        # F-021: prep() recorded that this step applies to self.column (it
        # raises at prep if the column is absent). If the column is missing at
        # bake/forge time we must NOT silently return zero features -- that
        # creates a strict-prep / silent-bake asymmetry and train/serve skew.
        # Fail loudly instead.
        if self.column not in data.columns:
            raise ValueError(
                f"Column '{self.column}' not found in data at bake time. "
                f"step_date was prepared with this column present; it must also "
                f"be present when applying the recipe to new data."
            )

        result = data.copy()

        # Ensure column is datetime
        if not pd.api.types.is_datetime64_any_dtype(result[self.column]):
            result[self.column] = pd.to_datetime(result[self.column])

        dt = result[self.column].dt

        # Build all date feature columns at once to avoid DataFrame fragmentation
        date_cols = {}
        for feature in self.features:
            feature_col_name = f"{self.column}_{feature}"

            if feature == "year":
                date_cols[feature_col_name] = dt.year
            elif feature == "month":
                date_cols[feature_col_name] = dt.month
            elif feature == "day":
                date_cols[feature_col_name] = dt.day
            elif feature == "dayofweek":
                date_cols[feature_col_name] = dt.dayofweek
            elif feature == "dayofyear":
                date_cols[feature_col_name] = dt.dayofyear
            elif feature == "quarter":
                date_cols[feature_col_name] = dt.quarter
            elif feature == "week":
                # M-R5: cast to int so week column is int64 (consistent with
                # other date features); isocalendar().week returns UInt32
                # which some sklearn estimators reject as a nullable type.
                date_cols[feature_col_name] = dt.isocalendar().week.astype(int)
            elif feature == "hour":
                date_cols[feature_col_name] = dt.hour
            elif feature == "minute":
                date_cols[feature_col_name] = dt.minute
            elif feature == "is_weekend":
                date_cols[feature_col_name] = (dt.dayofweek >= 5).astype(int)
            elif feature == "is_month_start":
                date_cols[feature_col_name] = dt.is_month_start.astype(int)
            elif feature == "is_month_end":
                date_cols[feature_col_name] = dt.is_month_end.astype(int)
            elif feature == "is_quarter_start":
                date_cols[feature_col_name] = dt.is_quarter_start.astype(int)
            elif feature == "is_quarter_end":
                date_cols[feature_col_name] = dt.is_quarter_end.astype(int)
            elif feature == "is_year_start":
                date_cols[feature_col_name] = dt.is_year_start.astype(int)
            elif feature == "is_year_end":
                date_cols[feature_col_name] = dt.is_year_end.astype(int)

        if date_cols:
            date_df = pd.DataFrame(date_cols, index=data.index)
            result = pd.concat([result, date_df], axis=1)

        # Remove original date column unless explicitly kept
        if not self.keep_original_date and self.column in result.columns:
            result = result.drop(columns=[self.column])

        return result


# Cyclic encoding periods for temporal features
CYCLIC_PERIODS = {
    "month": 12,
    "dayofweek": 7,
    "dayofyear": 365,
    "hour": 24,
    "minute": 60,
    "second": 60,
    "quarter": 4,
    "week": 52,
}


@dataclass
class StepCyclicEncode:
    """
    Create cyclic (sin/cos) encodings for circular/periodic features.

    Cyclic encoding represents periodic features like month, day of week, or hour
    using sine and cosine transformations. This preserves the circular nature of
    these features - for example, December (12) and January (1) are adjacent months,
    but integer encoding makes them appear distant.

    The encoding uses:
    - sin(2 * pi * value / period)
    - cos(2 * pi * value / period)

    This creates a 2D representation where similar values are close in space.

    Parameters
    ----------
    column : str
        Datetime column to extract and encode features from.
    features : List[str], optional
        Features to extract and encode cyclically. If None, uses
        ['month', 'dayofweek', 'hour'].
        Supported: 'month', 'dayofweek', 'dayofyear', 'hour', 'minute',
                   'second', 'quarter', 'week'
    include_original : bool, default=False
        Whether to also include the original integer-encoded features.
    keep_original_date : bool, default=False
        Whether to keep the original datetime column.
    skip : bool, default=False
        Skip this step.
    id : str, optional
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_cyclic_encode
    >>>
    >>> # Basic usage
    >>> rec = recipe(data, "sales ~ .").step_cyclic_encode(
    ...     column='date',
    ...     features=['month', 'dayofweek', 'hour']
    ... )
    >>>
    >>> # Keep original integers too
    >>> rec = recipe(data, "sales ~ .").step_cyclic_encode(
    ...     column='timestamp',
    ...     features=['hour', 'minute'],
    ...     include_original=True
    ... )

    Notes
    -----
    Why cyclic encoding matters:
    - Integer encoding: month 12 and month 1 are 11 units apart
    - Cyclic encoding: month 12 and month 1 are adjacent on the unit circle

    For features that are not truly cyclic (e.g., year), use regular StepDate
    instead.

    The sin/cos pair together uniquely identifies any position in the cycle.
    Using only sin or only cos would make some positions ambiguous.
    """

    column: str
    features: List[str] = None
    include_original: bool = False
    keep_original_date: bool = False
    skip: bool = False
    id: Optional[str] = None

    def __post_init__(self):
        if self.features is None:
            self.features = ["month", "dayofweek", "hour"]

        # Validate features
        invalid = [f for f in self.features if f not in CYCLIC_PERIODS]
        if invalid:
            raise ValueError(
                f"Invalid cyclic features: {invalid}. " f"Supported: {list(CYCLIC_PERIODS.keys())}"
            )

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepCyclicEncode":
        """
        Prepare cyclic encoding step.

        Parameters
        ----------
        data : pd.DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        PreparedStepCyclicEncode
            Prepared step ready to create cyclic features
        """
        if self.column not in data.columns:
            raise ValueError(f"Column '{self.column}' not found in data")

        return PreparedStepCyclicEncode(
            column=self.column,
            features=self.features,
            include_original=self.include_original,
            keep_original_date=self.keep_original_date,
        )


@dataclass
class PreparedStepCyclicEncode:
    """
    Prepared cyclic encoding step.

    Attributes
    ----------
    column : str
        Source datetime column
    features : List[str]
        Features to encode
    include_original : bool
        Whether to include integer features
    keep_original_date : bool
        Whether to keep original date column
    """

    column: str
    features: List[str]
    include_original: bool
    keep_original_date: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cyclic encoding to create sin/cos features.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform

        Returns
        -------
        pd.DataFrame
            Data with cyclic features added
        """
        # F-021: prep() recorded that this step applies to self.column (it
        # raises at prep if the column is absent). If the column is missing at
        # bake/forge time we must NOT silently return zero features -- that
        # creates a strict-prep / silent-bake asymmetry and train/serve skew.
        # Fail loudly instead.
        if self.column not in data.columns:
            raise ValueError(
                f"Column '{self.column}' not found in data at bake time. "
                f"step_cyclic_encode was prepared with this column present; it "
                f"must also be present when applying the recipe to new data."
            )

        result = data.copy()

        # Ensure column is datetime
        if not pd.api.types.is_datetime64_any_dtype(result[self.column]):
            result[self.column] = pd.to_datetime(result[self.column])

        dt = result[self.column].dt

        # Build cyclic features
        cyclic_cols = {}
        for feature in self.features:
            # Extract the raw value
            if feature == "month":
                values = dt.month
            elif feature == "dayofweek":
                values = dt.dayofweek
            elif feature == "dayofyear":
                values = dt.dayofyear
            elif feature == "hour":
                values = dt.hour
            elif feature == "minute":
                values = dt.minute
            elif feature == "second":
                values = dt.second
            elif feature == "quarter":
                values = dt.quarter
            elif feature == "week":
                values = dt.isocalendar().week
            else:
                continue

            period = CYCLIC_PERIODS[feature]

            # Compute sin/cos encoding
            # Adjust for 1-indexed features (month starts at 1, not 0)
            if feature in ["month", "dayofyear", "quarter", "week"]:
                # These are 1-indexed, so subtract 1 for proper encoding
                adjusted = (values - 1).astype(float)
            else:
                adjusted = values.astype(float)

            sin_values = np.sin(2 * np.pi * adjusted / period)
            cos_values = np.cos(2 * np.pi * adjusted / period)

            cyclic_cols[f"{self.column}_{feature}_sin"] = sin_values
            cyclic_cols[f"{self.column}_{feature}_cos"] = cos_values

            # Optionally include original integer encoding
            if self.include_original:
                cyclic_cols[f"{self.column}_{feature}"] = values

        if cyclic_cols:
            cyclic_df = pd.DataFrame(cyclic_cols, index=data.index)
            result = pd.concat([result, cyclic_df], axis=1)

        # Remove original date column unless explicitly kept
        if not self.keep_original_date and self.column in result.columns:
            result = result.drop(columns=[self.column])

        return result
