"""Recipe.step_* front door: timeseries.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

import warnings
from typing import TYPE_CHECKING, Any, List, Optional, Union

from py_recipes.front_door.aliases import (
    _UNSET,
    _resolve_date_column_name,
    _resolve_deprecated_alias,
)

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsTimeseries:
    """``Recipe.step_*`` methods."""

    def step_lag(
        self,
        columns: Optional[List[str]] = None,
        lags: Any = _UNSET,
        lag: Any = _UNSET,
        periods: Any = _UNSET,
        group_by: Optional[Union[str, List[str]]] = None,
        apply_at_inference: bool = True,
    ) -> "Recipe":
        """
        Create lag features for time series data.

        Creates lagged versions of specified columns to capture temporal patterns.

        Args:
            columns: Columns to create lags for (None = all numeric, USE-04)
            lags: List of lag periods (e.g., [1, 2, 7] for 1-day, 2-day, 7-day lags)
            lag: Deprecated alias for ``lags`` (USE-03).
            periods: Deprecated alias for ``lags`` (USE-03).
            group_by: Optional panel/group id column(s). When given, lags are
                computed within each group so the window resets at each series
                boundary (no cross-series leakage on stacked panel data).
                Mirrors ``step_hampel(group_by=...)``.
            apply_at_inference: Default True (strict): bake() raises
                ValueError if a column present at prep() time is missing at
                bake() time. Set False to degrade gracefully instead --
                missing source columns' lag outputs are NaN-filled rather
                than raising (§4.4 "Apply at inference = False").

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_lag(["sales", "price"], lags=[1, 7, 30])
            >>> rec = Recipe().step_lag(["sales"], lags=[1, 7], group_by="store_id")
            >>> # A covariate that may be missing at prediction time:
            >>> rec = Recipe().step_lag(["promo_flag"], lags=[1], apply_at_inference=False)
        """
        from py_recipes.steps.timeseries import StepLag

        # USE-03: harmonize lags / lag / periods (canonical = lags)
        resolved = _resolve_deprecated_alias("lags", lags, "lag", lag, "step_lag")
        resolved = _resolve_deprecated_alias("lags", resolved, "periods", periods, "step_lag")
        if resolved is _UNSET:
            raise TypeError("step_lag() missing required argument 'lags'")
        # A scalar lag (from lag=/periods=) is accepted and normalized to a list.
        if isinstance(resolved, int):
            resolved = [resolved]
        return self.add_step(
            StepLag(
                columns=columns,
                lags=resolved,
                group_by=group_by,
                apply_at_inference=apply_at_inference,
            )
        )

    def step_temporal_resample(
        self,
        date_column: Optional[str] = None,
        rule: str = "W",
        agg: Any = "mean",
        columns: Optional[List[str]] = None,
        group_by: Optional[Union[str, List[str]]] = None,
        label: str = "right",
        closed: str = "right",
        date_col: Optional[str] = None,
        time_column: Optional[str] = None,
    ) -> "Recipe":
        """Aggregate a regular series onto a coarser pandas offset (``rule``).

        Defaults to all numeric columns, including the outcome: ``bake``
        replaces the frame at the new frequency, so dropping the target
        leaves later steps (and ``Workflow.fit``) without ``y``. Pass
        ``group_by`` on stacked panel data so each series is resampled
        independently.

        The date/time column is ``date_column`` (default ``"date"``).
        ``date_col`` and ``time_column`` are accepted aliases.
        """
        from py_recipes.steps.timeseries_resample import StepTemporalResample

        date_column = _resolve_date_column_name(
            "step_temporal_resample",
            date_column=date_column,
            date_col=date_col,
            time_column=time_column,
            default="date",
        )
        return self.add_step(
            StepTemporalResample(
                date_column=date_column,
                rule=rule,
                agg=agg,
                columns=columns,
                group_by=group_by,
                label=label,
                closed=closed,
            )
        )

    def step_diff(
        self,
        columns: Optional[List[str]] = None,
        lag: Any = _UNSET,
        differences: int = 1,
        lags: Any = _UNSET,
        periods: Any = _UNSET,
    ) -> "Recipe":
        """
        Create differenced features.

        Computes differences between consecutive observations to make
        time series stationary.

        Args:
            columns: Columns to difference (None = all numeric)
            lag: Period for differencing (default 1)
            differences: Number of times to difference (default 1)
            lags: Deprecated alias for ``lag`` (USE-03).
            periods: Deprecated alias for ``lag`` (USE-03).

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_diff(["sales"], lag=1)
            >>> rec = Recipe().step_diff(["price"], lag=7, differences=2)
        """
        from py_recipes.steps.timeseries import StepDiff

        # USE-03: harmonize lag / lags / periods (canonical = lag)
        resolved = _resolve_deprecated_alias("lag", lag, "lags", lags, "step_diff")
        resolved = _resolve_deprecated_alias("lag", resolved, "periods", periods, "step_diff")
        if resolved is _UNSET:
            resolved = 1  # preserve historical default
        return self.add_step(StepDiff(columns=columns, lag=resolved, differences=differences))

    def step_pct_change(
        self,
        columns: Optional[List[str]] = None,
        periods: Any = _UNSET,
        lag: Any = _UNSET,
        lags: Any = _UNSET,
    ) -> "Recipe":
        """
        Create percent change features.

        Computes percentage changes between consecutive observations.

        Args:
            columns: Columns to compute percent changes for (None = all numeric)
            periods: Number of periods for change calculation (default 1)
            lag: Deprecated alias for ``periods`` (USE-03).
            lags: Deprecated alias for ``periods`` (USE-03).

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_pct_change(["sales", "revenue"])
            >>> rec = Recipe().step_pct_change(["price"], periods=7)
        """
        from py_recipes.steps.timeseries import StepPctChange

        # USE-03: harmonize periods / lag / lags (canonical = periods)
        resolved = _resolve_deprecated_alias("periods", periods, "lag", lag, "step_pct_change")
        resolved = _resolve_deprecated_alias("periods", resolved, "lags", lags, "step_pct_change")
        if resolved is _UNSET:
            resolved = 1  # preserve historical default
        return self.add_step(StepPctChange(columns=columns, periods=resolved))

    def step_rolling(
        self,
        columns: Optional[List[str]] = None,
        window: Union[int, List[int], None] = None,
        stats: Any = _UNSET,
        closed: str = "left",
        statistics: Any = _UNSET,
        exclude_current: Any = _UNSET,
        group_by: Optional[Union[str, List[str]]] = None,
        apply_at_inference: bool = True,
    ) -> "Recipe":
        """
        Create rolling window statistics.

        Computes statistics over rolling windows (mean, std, min, max, sum).

        Args:
            columns: Columns to compute rolling stats for (None = all numeric, USE-04)
            window: Size of rolling window (int) or list of window sizes (e.g., [3, 6, 12])
            stats: Statistics to compute (default ["mean"])
                   Options: "mean", "std", "min", "max", "sum"
            closed: Which side of interval to close (default 'left').
                   - 'left': Exclude current row (prevents data leakage, recommended)
                   - 'right': Exclude first row in window
                   - 'both': Include all rows in window
                   - 'neither': Exclude both endpoints
            statistics: Deprecated alias for ``stats`` (USE-02).
            exclude_current: Deprecated alias for the leakage guard (USE-05).
                ``True`` maps to ``closed='left'``; ``False`` maps to ``closed='both'``.
            group_by: Optional panel/group id column(s). When given, rolling
                statistics are computed within each group so the window resets
                at each series boundary (no cross-series leakage on stacked
                panel data). Mirrors ``step_hampel(group_by=...)``.
            apply_at_inference: Default True (strict): bake() raises
                ValueError if a column present at prep() time is missing at
                bake() time. Set False to degrade gracefully instead --
                missing source columns' rolling-stat outputs are NaN-filled
                rather than raising (§4.4 "Apply at inference = False").

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_rolling(["sales"], window=7, stats=["mean", "std"])
            >>> rec = Recipe().step_rolling(["price"], window=30, stats=["min", "max"])
            >>> # Multiple windows at once
            >>> rec = Recipe().step_rolling(["sales"], window=[3, 6, 12], stats=["mean"])
            >>> # Include current observation (not recommended for forecasting)
            >>> rec = Recipe().step_rolling(["sales"], window=7, closed='both')
            >>> # Panel data: window resets per series
            >>> rec = Recipe().step_rolling(["sales"], window=7, group_by="store_id")
            >>> # A covariate that may be missing at prediction time:
            >>> rec = Recipe().step_rolling(["promo_flag"], window=7, apply_at_inference=False)
        """
        from py_recipes.steps.timeseries import StepRolling

        if window is None:
            raise TypeError("step_rolling() missing required argument 'window'")
        # USE-02: harmonize stats / statistics (canonical = stats)
        resolved_stats = _resolve_deprecated_alias(
            "stats", stats, "statistics", statistics, "step_rolling"
        )
        if resolved_stats is _UNSET:
            resolved_stats = None  # StepRolling defaults to ["mean"]
        # USE-05: harmonize closed / exclude_current (canonical = closed)
        if exclude_current is not _UNSET:
            warnings.warn(
                "step_rolling: parameter 'exclude_current' is deprecated; "
                "use 'closed' instead ('left' excludes the current row, "
                "'both' includes it).",
                DeprecationWarning,
                stacklevel=2,
            )
            closed = "left" if exclude_current else "both"
        return self.add_step(
            StepRolling(
                columns=columns,
                window=window,
                stats=resolved_stats,
                closed=closed,
                group_by=group_by,
                apply_at_inference=apply_at_inference,
            )
        )

    def step_cumcount_sign(
        self,
        columns: Optional[List[str]] = None,
        zero_handling: str = "own_sign",
        nan_handling: str = "skip",
        start_at: int = 1,
        group_by: Optional[Union[str, List[str]]] = None,
        suffix: str = "_signrun",
        keep_original: bool = True,
    ) -> "Recipe":
        """
        Consecutive same-sign run length (streak length) per column.

        For each target column, counts how many consecutive observations
        (including the current one) share the same sign, resetting the counter at
        each sign flip — the classic up/down streak-length feature. The scan is
        strictly causal (current + prior rows only), so it is leak-safe. Pass
        ``group_by`` for panel data so the counter resets at each series boundary.
        Assumes the data is sorted in time order (warns otherwise).

        Args:
            columns: Columns to scan (None = all_numeric_predictors())
            zero_handling: 'own_sign' (0 is its own sign), 'carry' (0 inherits the
                previous non-zero sign), or 'reset' (a 0 resets the streak)
            nan_handling: 'skip' (NaN emits NaN, run state preserved) or 'reset'
            start_at: First-observation value — 1 (streak length) or 0
            group_by: Optional panel/group id column(s); counter resets per group
            suffix: Output column suffix; output is ``f"{col}{suffix}"``
            keep_original: If False, drop the source columns after creating runs

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_cumcount_sign(["returns"])
            >>> rec = Recipe().step_cumcount_sign(["ret"], group_by="ticker")
        """
        from py_recipes.steps.cumcount_sign import StepCumcountSign

        return self.add_step(
            StepCumcountSign(
                columns=columns,
                zero_handling=zero_handling,
                nan_handling=nan_handling,
                start_at=start_at,
                group_by=group_by,
                suffix=suffix,
                keep_original=keep_original,
            )
        )

    def step_date(
        self, column: str, features: Optional[List[str]] = None, keep_original_date: bool = False
    ) -> "Recipe":
        """
        Extract date/time features from datetime columns.

        Creates features like year, month, day, dayofweek, quarter, etc.

        Args:
            column: Datetime column to extract features from
            features: List of features to extract (default ["year", "month", "day", "dayofweek"])
                     Options: "year", "month", "day", "dayofweek", "dayofyear", "quarter",
                             "week", "hour", "minute", "is_weekend", "is_month_start",
                             "is_month_end", "is_quarter_start", "is_quarter_end",
                             "is_year_start", "is_year_end"
            keep_original_date: Whether to keep the original date column (default: False)

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_date("date", features=["year", "month", "dayofweek"])
            >>> rec = Recipe().step_date("timestamp", features=["hour", "is_weekend"])
        """
        from py_recipes.steps.timeseries import StepDate

        return self.add_step(
            StepDate(column=column, features=features, keep_original_date=keep_original_date)
        )

    def step_harmonic(self, column: str, frequency: int = 1, period: float = 1.0) -> "Recipe":
        """
        Create harmonic (Fourier) basis functions.

        Args:
            column: Column to create harmonics for
            frequency: Number of harmonics/cycles
            period: Period of seasonality

        Returns:
            Self for method chaining
        """
        from py_recipes.steps.basis import StepHarmonic

        return self.add_step(StepHarmonic(column=column, frequency=frequency, period=period))

    def step_holiday(
        self,
        date_column: str,
        country: str = "US",
        holidays: Optional[List[str]] = None,
        prefix: str = "holiday_",
    ) -> "Recipe":
        """
        Add holiday indicator features.

        Creates binary indicators for holidays, useful for capturing
        holiday effects in time series models. Uses pytimetk if available.

        Args:
            date_column: Column containing dates
            country: Country code for holidays (e.g., 'US', 'UK', 'CA')
            holidays: List of specific holidays (None = all major holidays)
            prefix: Prefix for created columns

        Returns:
            Self for method chaining

        Examples:
            >>> rec = Recipe().step_holiday('date', country='US')
            >>> rec = Recipe().step_holiday('date', holidays=["Christmas Day", "New Year's Day"])
        """
        from py_recipes.steps.timeseries_extended import StepHoliday

        return self.add_step(
            StepHoliday(date_column=date_column, country=country, holidays=holidays, prefix=prefix)
        )

    def step_fourier(
        self, date_column: str, period: float, K: int = 5, prefix: str = "fourier_"
    ) -> "Recipe":
        """
        Add Fourier features for seasonality.

        Creates sine and cosine features at different frequencies to capture
        seasonal patterns. Works with pytimetk if available.

        Args:
            date_column: Column containing dates or numeric time index
            period: Period of seasonality (e.g., 365 for yearly, 12 for monthly)
            K: Number of Fourier term pairs to include
            prefix: Prefix for created columns

        Returns:
            Self for method chaining

        Examples:
            >>> # Yearly seasonality with 5 Fourier pairs
            >>> rec = Recipe().step_fourier('date', period=365, K=5)
            >>> # Monthly seasonality
            >>> rec = Recipe().step_fourier('month', period=12, K=3)
        """
        from py_recipes.steps.timeseries_extended import StepFourier

        return self.add_step(
            StepFourier(date_column=date_column, period=period, K=K, prefix=prefix)
        )

    def step_timeseries_signature(
        self, date_column: str, features: Optional[List[str]] = None, prefix: str = ""
    ) -> "Recipe":
        """
        Extract comprehensive time-based features from dates.

        Creates 15+ time features including hour, day, month, quarter, year,
        day of week, weekend indicators, etc. Uses pytimetk if available.

        Args:
            date_column: Column containing dates
            features: List of specific features to extract (None = all)
            prefix: Prefix for created columns

        Returns:
            Self for method chaining

        Examples:
            >>> # Extract all time features
            >>> rec = Recipe().step_timeseries_signature('date')
            >>> # Extract specific features
            >>> rec = Recipe().step_timeseries_signature('date', features=['month', 'day_of_week'])
        """
        from py_recipes.steps.timeseries_extended import StepTimeseriesSignature

        return self.add_step(
            StepTimeseriesSignature(date_column=date_column, features=features, prefix=prefix)
        )

    def step_lead(
        self,
        columns: Optional[List[str]] = None,
        leads: Any = _UNSET,
        prefix: str = "lead_",
        lags: Any = _UNSET,
        periods: Any = _UNSET,
        group_by: Optional[Union[str, List[str]]] = None,
    ) -> "Recipe":
        """
        Create lead (future) features.

        Creates features that look ahead in time, useful for prediction tasks.
        Works with pytimetk if available. A lead uses future values, so the
        column it adds is an outcome to build, not a predictor. On a stacked
        panel, ``group_by`` resets the shift at each series boundary.

        Args:
            columns: Columns to create leads for (None = all numeric, USE-04)
            leads: List of lead periods (e.g., [1, 2, 7])
            prefix: Prefix for created columns
            lags: Deprecated alias for ``leads`` (USE-03).
            periods: Deprecated alias for ``leads`` (USE-03).
            group_by: Optional panel/group id column(s). Leads are computed
                within each group so the look-ahead does not cross series.
                The same type ``StepLead.group_by`` already accepts.

        Returns:
            Self for method chaining

        Examples:
            >>> # 1-step and 7-step ahead features
            >>> rec = Recipe().step_lead(['sales', 'price'], leads=[1, 7])
            >>> # Panel target: the lead stays inside each store
            >>> rec = Recipe().step_lead(['sales'], leads=[1], group_by='store')
        """
        from py_recipes.steps.timeseries_extended import StepLead

        # USE-03: harmonize leads / lags / periods (canonical = leads)
        resolved = _resolve_deprecated_alias("leads", leads, "lags", lags, "step_lead")
        resolved = _resolve_deprecated_alias("leads", resolved, "periods", periods, "step_lead")
        if resolved is _UNSET:
            raise TypeError("step_lead() missing required argument 'leads'")
        if isinstance(resolved, int):
            resolved = [resolved]
        return self.add_step(
            StepLead(columns=columns, leads=resolved, prefix=prefix, group_by=group_by)
        )

    def step_ewm(
        self,
        columns: Optional[List[str]] = None,
        span: int = 10,
        statistics: Any = _UNSET,
        prefix: str = "ewm_",
        stats: Any = _UNSET,
    ) -> "Recipe":
        """
        Create exponentially weighted moving (EWM) features.

        Computes EWM statistics giving more weight to recent observations.
        Useful for capturing trends and momentum.

        Args:
            columns: Columns to compute EWM for (None = all numeric, USE-04)
            span: Span for exponential weighting (smaller = more recent weight)
            statistics: Statistics to compute ('mean', 'std', 'var')
            prefix: Prefix for created columns
            stats: Deprecated alias for ``statistics`` (USE-02).

        Returns:
            Self for method chaining

        Examples:
            >>> # EWM mean with span of 10
            >>> rec = Recipe().step_ewm(['sales'], span=10, statistics=['mean'])
            >>> # EWM mean and std
            >>> rec = Recipe().step_ewm(['price'], span=20, statistics=['mean', 'std'])
        """
        from py_recipes.steps.timeseries_extended import StepEwm

        # USE-02: harmonize statistics / stats (canonical = statistics)
        resolved_stats = _resolve_deprecated_alias(
            "statistics", statistics, "stats", stats, "step_ewm"
        )
        if resolved_stats is _UNSET:
            resolved_stats = None  # StepEwm defaults internally
        return self.add_step(
            StepEwm(columns=columns, span=span, statistics=resolved_stats, prefix=prefix)
        )

    def step_expanding(
        self,
        columns: Optional[List[str]] = None,
        statistics: Any = _UNSET,
        prefix: str = "expanding_",
        min_periods: int = 1,
        exclude_current: bool = True,
        stats: Any = _UNSET,
        closed: Any = _UNSET,
    ) -> "Recipe":
        """
        Create expanding window features.

        Computes cumulative statistics from the start to each point.
        Useful for running totals, cumulative averages, etc.

        Args:
            columns: Columns to compute expanding stats for (None = all numeric, USE-04)
            statistics: Statistics to compute ('mean', 'std', 'sum', 'min', 'max')
            prefix: Prefix for created columns
            min_periods: Minimum periods required
            exclude_current: If True (default), exclude current observation from
                calculation to prevent data leakage. Similar to closed='left'
                in rolling windows.
            stats: Deprecated alias for ``statistics`` (USE-02).
            closed: Deprecated alias for the leakage guard (USE-05).
                ``'left'`` maps to ``exclude_current=True``; ``'both'`` maps to
                ``exclude_current=False``.

        Returns:
            Self for method chaining

        Examples:
            >>> # Cumulative mean (excludes current observation by default)
            >>> rec = Recipe().step_expanding(['sales'], statistics=['mean'])
            >>> # Running total with current observation included
            >>> rec = Recipe().step_expanding(['revenue'], statistics=['sum'], exclude_current=False)
        """
        from py_recipes.steps.timeseries_extended import StepExpanding

        # USE-02: harmonize statistics / stats (canonical = statistics)
        resolved_stats = _resolve_deprecated_alias(
            "statistics", statistics, "stats", stats, "step_expanding"
        )
        if resolved_stats is _UNSET:
            resolved_stats = None  # StepExpanding defaults internally
        # USE-05: harmonize exclude_current / closed (canonical = exclude_current)
        if closed is not _UNSET:
            warnings.warn(
                "step_expanding: parameter 'closed' is deprecated; use "
                "'exclude_current' instead ('left' -> True, 'both' -> False).",
                DeprecationWarning,
                stacklevel=2,
            )
            if closed == "left":
                exclude_current = True
            elif closed == "both":
                exclude_current = False
            else:
                raise ValueError(
                    "step_expanding: deprecated 'closed' alias only supports "
                    f"'left' or 'both', got {closed!r}."
                )
        return self.add_step(
            StepExpanding(
                columns=columns,
                statistics=resolved_stats,
                prefix=prefix,
                min_periods=min_periods,
                exclude_current=exclude_current,
            )
        )
