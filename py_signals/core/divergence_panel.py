"""
DivergencePanel: Main container for aligned fundamental-forward data.

This module provides the primary user-facing class for working with aligned
fundamental and forward data after divergence computation. It supports filtering,
transformation, cohort analysis, and export operations.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.exceptions import ConfigurationError, InsufficientDataError
from py_signals.utils.validation import (
    _has_multiple_groups,
    _series_keys,
    _validate_date_column,
    _validate_required_columns,
    _validate_vintage_integrity,
)

if TYPE_CHECKING:
    from py_signals.core.cohort import Cohort, CohortCollection


class DivergencePanel:
    """
    Main container for aligned fundamental-forward data with divergence.

    This is the primary user-facing class after alignment. It holds aligned
    fundamental-forward data with computed divergence values and provides
    comprehensive filtering, transformation, and analysis capabilities.

    Required columns after alignment:
    - observation_date: datetime - When the observation was made
    - target_period: str - Target/delivery period (e.g., "2025-03")
    - relative_horizon: int - Months to settlement (1=M+1, 2=M+2, etc.)
    - fundamental_value: float - Fundamental/forecast value
    - forward_value: float - Forward/futures price
    - divergence: float - Computed divergence
    - data_vintage: datetime - When the data became available
    - settlement_value: float - Actual settlement (NaN if not yet settled)

    Optional column:
    - group: str - Series the row belongs to (hub, region, product ...). Present when
      :func:`align` was given grouped inputs; it is not required.

    All transformation methods are immutable and return new DivergencePanel instances.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with required columns
    validate : bool, default True
        Whether to validate required columns on construction

    Attributes
    ----------
    _data : pd.DataFrame
        Internal DataFrame with divergence panel data

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> df = pd.DataFrame({
    ...     'observation_date': ['2025-01-15', '2025-01-16'],
    ...     'target_period': ['2025-03', '2025-03'],
    ...     'relative_horizon': [2, 2],
    ...     'fundamental_value': [45.2, 45.5],
    ...     'forward_value': [44.8, 45.0],
    ...     'divergence': [0.4, 0.5],
    ...     'data_vintage': ['2025-01-10', '2025-01-15'],
    ...     'settlement_value': [np.nan, np.nan]
    ... })
    >>> panel = DivergencePanel.from_dataframe(df)
    >>> panel.n_rows
    2
    >>> filtered = panel.at_horizon(2)
    >>> filtered.n_rows
    2
    """

    REQUIRED_COLUMNS = [
        "observation_date",
        "target_period",
        "relative_horizon",
        "fundamental_value",
        "forward_value",
        "divergence",
        "data_vintage",
        "settlement_value",
    ]

    def __init__(self, data: pd.DataFrame, validate: bool = True) -> None:
        """
        Initialize DivergencePanel.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame with divergence panel data
        validate : bool, default True
            Whether to validate required columns and, when ``data_vintage`` is
            present, re-check vintage integrity.

        Raises
        ------
        ConfigurationError
            If required columns are missing or have invalid types
        VintageIntegrityError
            If ``validate=True`` and any ``data_vintage`` is after
            ``observation_date``
        """
        if validate:
            _validate_required_columns(
                data, self.REQUIRED_COLUMNS, context="DivergencePanel"
            )

        # Create a copy and normalize columns
        df = data.copy()

        # Validate and convert date columns
        df["observation_date"] = _validate_date_column(
            df, "observation_date", context="DivergencePanel"
        )
        df["data_vintage"] = _validate_date_column(
            df, "data_vintage", context="DivergencePanel"
        )

        if validate:
            dated = df.loc[df["data_vintage"].notna()]
            if len(dated) > 0:
                _validate_vintage_integrity(
                    dated,
                    observation_date_col="observation_date",
                    vintage_col="data_vintage",
                    raise_on_violation=True,
                    context="DivergencePanel",
                )

        # Ensure target_period is string
        df["target_period"] = df["target_period"].astype(str)

        # Validate numeric columns
        numeric_cols = [
            "relative_horizon",
            "fundamental_value",
            "forward_value",
            "divergence",
            "settlement_value",
        ]
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                try:
                    df[col] = pd.to_numeric(df[col])
                except Exception as e:
                    raise ConfigurationError(
                        f"Column '{col}' cannot be converted to numeric: {e}",
                        parameter=col,
                    ) from e

        # Ensure relative_horizon is integer type
        df["relative_horizon"] = df["relative_horizon"].astype(int)

        # Sort for consistent behavior
        sort_keys = ["observation_date", "target_period"]
        if "group" in df.columns:
            sort_keys.append("group")
        df = df.sort_values(sort_keys).reset_index(drop=True)

        self._data = df
        self._alignment_report: dict | None = None

    def _derive(self, data: pd.DataFrame) -> DivergencePanel:
        """New panel from a filtered or transformed frame, carrying the alignment report."""
        new = DivergencePanel(data=data, validate=False)
        new._alignment_report = self._alignment_report
        return new

    @property
    def alignment_report(self) -> dict | None:
        """Drop accounting recorded by :func:`align`, or ``None`` for any other panel.

        A copy with the keys ``fundamental_rows``, ``forward_rows``, ``panel_rows``,
        ``dropped_m0_forward_rows`` (forward rows at M+0 with no fundamental row),
        ``dropped_vintage_lag_rows`` (rows removed by ``vintage_lag_days``) and
        ``cleared_premature_settlements`` (settlement values blanked on rows before
        the delivery month). Filtering and transforming methods carry the report
        forward unchanged, so it describes the original alignment, not the filtered
        view. A panel built directly (including from :meth:`to_dataframe`) reports
        ``None``.
        """
        if self._alignment_report is None:
            return None
        return dict(self._alignment_report)

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        validate: bool = True,
    ) -> DivergencePanel:
        """
        Create DivergencePanel from a pandas DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with required columns
        validate : bool, default True
            Whether to validate required columns

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance

        Raises
        ------
        ConfigurationError
            If required columns are missing or invalid
        """
        return cls(data=df, validate=validate)

    @classmethod
    def from_csv(
        cls,
        filepath: str | Path,
        validate: bool = True,
        **read_csv_kwargs,
    ) -> DivergencePanel:
        """
        Create DivergencePanel from a CSV file.

        Parameters
        ----------
        filepath : str or Path
            Path to CSV file
        validate : bool, default True
            Whether to validate required columns
        **read_csv_kwargs
            Additional keyword arguments passed to pd.read_csv

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance

        Raises
        ------
        ConfigurationError
            If file cannot be read or required columns are missing
        """
        try:
            df = pd.read_csv(filepath, **read_csv_kwargs)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to read CSV file '{filepath}': {e}"
            ) from e

        return cls(data=df, validate=validate)

    # ========================================================================
    # Properties
    # ========================================================================

    @property
    def n_rows(self) -> int:
        """
        Get the number of rows in the panel.

        Returns
        -------
        int
            Number of rows
        """
        return len(self._data)

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Get the date range of observation dates.

        Returns
        -------
        tuple[pd.Timestamp, pd.Timestamp]
            (min_date, max_date) of observation dates
        """
        return (
            self._data["observation_date"].min(),
            self._data["observation_date"].max(),
        )

    @property
    def horizons(self) -> list[int]:
        """
        Get unique relative horizons in the panel.

        Returns
        -------
        list[int]
            Sorted list of unique relative horizons
        """
        return sorted(self._data["relative_horizon"].unique().tolist())

    @property
    def target_periods(self) -> list[str]:
        """
        Get unique target periods in the panel.

        Returns
        -------
        list[str]
            Sorted list of unique target periods
        """
        return sorted(self._data["target_period"].unique().tolist())

    # ========================================================================
    # Filtering Methods (return new DivergencePanel)
    # ========================================================================

    def as_of(self, date: str | pd.Timestamp) -> DivergencePanel:
        """
        Filter panel to a point-in-time view.

        Returns only rows where observation_date <= date, enforcing the
        time-travel discipline that we only see data available at that time.

        Parameters
        ----------
        date : str or pd.Timestamp
            The point-in-time date

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance filtered to the specified date

        Raises
        ------
        ConfigurationError
            If date cannot be parsed

        Examples
        --------
        >>> panel_pit = panel.as_of("2025-01-15")
        """
        try:
            from py_signals.utils.datetime_helpers import (
                align_timestamp_to_series_tz,
            )

            cutoff_date = align_timestamp_to_series_tz(
                pd.Timestamp(date), self._data["observation_date"]
            )
        except Exception as e:
            raise ConfigurationError(
                f"Cannot parse date '{date}' for as_of filter: {e}",
                parameter="date",
            ) from e

        filtered_df = self._data[self._data["observation_date"] <= cutoff_date].copy()

        # Return new instance, skipping validation since data is already validated
        return self._derive(filtered_df)

    def at_horizon(self, h: int | list[int] | range) -> DivergencePanel:
        """
        Filter panel to specific horizon(s).

        Parameters
        ----------
        h : int, list[int], or range
            Horizon(s) to filter to (e.g., 2 for M+2, [1, 2, 3], range(1, 7))

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance filtered to specified horizon(s)

        Notes
        -----
        Settlement is horizon 0 (M+0) and only M+0 rows carry the settlement
        value, so a slice without 0 yields incomplete cohorts that
        convergence analysis skips. For entry-horizon-to-settlement metrics
        there is no need to slice: call
        ``analyze_convergence(panel.as_cohorts(), horizons=[h, 0])`` and read
        the ``get_horizon(0)`` row, which holds the h-to-settlement
        compression rate and directional consistency.

        Examples
        --------
        >>> panel_m2 = panel.at_horizon(2)
        >>> panel_m2_m4 = panel.at_horizon([2, 3, 4])
        >>> panel_m2_m6 = panel.at_horizon(range(2, 7))
        """
        if isinstance(h, int):
            horizons = [h]
        elif isinstance(h, range):
            horizons = list(h)
        else:
            horizons = list(h)

        filtered_df = self._data[self._data["relative_horizon"].isin(horizons)].copy()

        return self._derive(filtered_df)

    def at_target(self, target: str | list[str]) -> DivergencePanel:
        """
        Filter panel to specific target period(s).

        Parameters
        ----------
        target : str or list[str]
            Target period(s) to filter to (e.g., "2025-03")

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance filtered to specified target(s)

        Examples
        --------
        >>> panel_mar25 = panel.at_target("2025-03")
        >>> panel_q1 = panel.at_target(["2025-01", "2025-02", "2025-03"])
        """
        if isinstance(target, str):
            targets = [target]
        else:
            targets = list(target)

        filtered_df = self._data[self._data["target_period"].isin(targets)].copy()

        return self._derive(filtered_df)

    def filter_dates(
        self,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> DivergencePanel:
        """
        Filter panel to a date range.

        Parameters
        ----------
        start : str, pd.Timestamp, or None
            Start date (inclusive). If None, no lower bound.
        end : str, pd.Timestamp, or None
            End date (inclusive). If None, no upper bound.

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance filtered to date range

        Raises
        ------
        ConfigurationError
            If dates cannot be parsed

        Examples
        --------
        >>> panel_2024 = panel.filter_dates(start="2024-01-01", end="2024-12-31")
        >>> panel_recent = panel.filter_dates(start="2024-01-01")
        """
        filtered_df = self._data.copy()

        # Align the comparison bound's timezone-awareness with the column's, so a
        # tz-aware observation_date (e.g. from a DB/API ingest) does not raise a raw
        # "Invalid comparison between datetime64[ns, UTC] and Timestamp" TypeError.
        col_tz = getattr(filtered_df["observation_date"].dtype, "tz", None)

        def _align_tz(ts: pd.Timestamp) -> pd.Timestamp:
            if col_tz is not None and ts.tzinfo is None:
                return ts.tz_localize(col_tz)
            if col_tz is None and ts.tzinfo is not None:
                return ts.tz_localize(None)
            return ts

        if start is not None:
            try:
                start_date = _align_tz(pd.Timestamp(start))
            except Exception as e:
                raise ConfigurationError(
                    f"Cannot parse start date '{start}': {e}", parameter="start"
                ) from e
            filtered_df = filtered_df[filtered_df["observation_date"] >= start_date]

        if end is not None:
            try:
                end_date = _align_tz(pd.Timestamp(end))
            except Exception as e:
                raise ConfigurationError(
                    f"Cannot parse end date '{end}': {e}", parameter="end"
                ) from e
            filtered_df = filtered_df[filtered_df["observation_date"] <= end_date]

        return self._derive(filtered_df)

    # ========================================================================
    # Divergence Methods (return new DivergencePanel with added columns)
    # ========================================================================

    def compute_divergence(
        self,
        method: str = "simple",
    ) -> DivergencePanel:
        """
        Compute divergence using specified method.

        This method recalculates the divergence column using the specified
        methodology. Note that the divergence column should already exist
        from the alignment process, but this allows recomputation with
        different methods.

        Parameters
        ----------
        method : str, default "simple"
            Divergence calculation method:
            - "simple": fundamental_value - forward_value
            - "percentage": (fundamental_value - forward_value) / forward_value * 100
            - "log": ln(fundamental_value / forward_value)

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance with updated divergence column

        Raises
        ------
        ConfigurationError
            If method is invalid

        Examples
        --------
        >>> # Simple difference
        >>> panel_simple = panel.compute_divergence(method='simple')
        >>> # Percentage difference
        >>> panel_pct = panel.compute_divergence(method='percentage')
        >>> # Log difference
        >>> panel_log = panel.compute_divergence(method='log')
        """
        valid_methods = {"simple", "percentage", "log"}
        if method not in valid_methods:
            raise ConfigurationError(
                f"Invalid divergence method '{method}'. "
                f"Must be one of: {sorted(valid_methods)}",
                parameter="method",
            )

        data_copy = self._data.copy()
        fund = data_copy["fundamental_value"]
        fwd = data_copy["forward_value"]

        if method == "simple":
            data_copy["divergence"] = fund - fwd
        elif method == "percentage":
            # Avoid division by zero (warns if forward values are at/near zero)
            from py_signals.utils.validation import warn_unsafe_divergence

            warn_unsafe_divergence("percentage", fund, fwd)
            with np.errstate(divide="ignore", invalid="ignore"):
                data_copy["divergence"] = (fund - fwd) / fwd * 100
            data_copy["divergence"] = data_copy["divergence"].replace(
                [np.inf, -np.inf], np.nan
            )
        elif method == "log":
            # Avoid log of zero or negative (warns if values are non-positive)
            from py_signals.utils.validation import warn_unsafe_divergence

            warn_unsafe_divergence("log", fund, fwd)
            with np.errstate(divide="ignore", invalid="ignore"):
                data_copy["divergence"] = np.log(fund / fwd)
            data_copy["divergence"] = data_copy["divergence"].replace(
                [np.inf, -np.inf], np.nan
            )

        return self._derive(data_copy)

    def z_score(
        self,
        window: int = 252,
        within: str | None = "month",
    ) -> DivergencePanel:
        """
        Add divergence_zscore column.

        Computes rolling z-score of divergence values.  The default
        ``within='month'`` standardises within each calendar month of
        ``target_period`` so seasonal commodities are compared to like months.
        A panel with more than one ``group`` is standardised inside each
        series. One group, or no ``group`` column, is unchanged.

        Pass ``within=None`` or ``within='relative_horizon'`` to restore the
        old pooled-across-targets behaviour.

        Parameters
        ----------
        window : int, default 252
            Rolling window size in observations (default ~1 trading year).
        within : {'relative_horizon', 'target_period', 'month', None}, default ``'month'``
            Grouping dimension for standardisation:

            - ``'month'`` — standardise within each calendar month extracted
              from ``target_period`` (default; seasonal commodities).
            - ``None`` / ``'relative_horizon'`` — pool across all target
              periods within each ``relative_horizon``.
            - ``'target_period'`` — standardise within each individual
              settlement month.

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance with divergence_zscore column added.

        Raises
        ------
        ConfigurationError
            If *within* is not one of the accepted values.

        Examples
        --------
        >>> panel_z = panel.z_score(window=252)
        >>> panel_z_tp = panel.z_score(window=252, within='target_period')
        >>> df = panel_z.to_dataframe()
        >>> print(df[['divergence', 'divergence_zscore']])
        """
        _WITHIN_VALUES = {"relative_horizon", "target_period", "month", None}
        if within not in _WITHIN_VALUES:
            raise ConfigurationError(
                f"Invalid within='{within}'. "
                f"Must be one of: {sorted(str(v) for v in _WITHIN_VALUES)}",
                parameter="within",
            )

        data_copy = self._data.copy()
        data_copy = data_copy.sort_values("observation_date")

        min_periods = min(30, max(1, window // 4))

        def _rolling_zscore(series: pd.Series) -> pd.Series:
            rm = series.rolling(window=window, min_periods=min_periods).mean()
            rs = series.rolling(window=window, min_periods=min_periods).std()
            with np.errstate(divide="ignore", invalid="ignore"):
                return (series - rm) / rs

        # Build grouping key
        if within is None or within == "relative_horizon":
            group_key = "relative_horizon"
        elif within == "target_period":
            group_key = "target_period"
        else:  # within == 'month'
            data_copy["_month_key"] = pd.PeriodIndex(
                data_copy["target_period"], freq="M"
            ).month
            group_key = "_month_key"

        # More than one series: standardise inside each series. One series
        # keeps the historical key, so an ungrouped panel is unchanged.
        data_copy["divergence_zscore"] = data_copy.groupby(
            _series_keys(data_copy, group_key)
        )["divergence"].transform(_rolling_zscore)

        # Drop helper column if added
        if "_month_key" in data_copy.columns:
            data_copy = data_copy.drop(columns=["_month_key"])

        data_copy = data_copy.sort_values(
            ["observation_date", "target_period"]
        ).reset_index(drop=True)

        return self._derive(data_copy)

    def percentile_rank(
        self,
        window: int = 252,
        within: str | None = None,
    ) -> DivergencePanel:
        """
        Add divergence_percentile column.

        Computes rolling percentile rank of divergence values.  Values range
        from 0 to 100.  By default (``within=None``) ranks are computed
        within each ``relative_horizon`` bucket pooled across all target periods.

        .. note::
            Pooling across target_periods is fast but can rank a divergence
            misleadingly when target periods sit at different absolute price
            levels.  Prefer ``within='target_period'`` or ``within='month'``
            for seasonally structured commodities.

        Parameters
        ----------
        window : int, default 252
            Rolling window size in observations (default ~1 trading year).
        within : {'relative_horizon', 'target_period', 'month', None}, default None
            Grouping dimension for ranking:

            - ``None`` / ``'relative_horizon'`` — pool within horizon bucket
              (backward-compatible default).
            - ``'target_period'`` — rank within each individual settlement month.
            - ``'month'`` — rank within each calendar month extracted from
              ``target_period``.

        Returns
        -------
        DivergencePanel
            New DivergencePanel instance with divergence_percentile column added.

        Raises
        ------
        ConfigurationError
            If *within* is not one of the accepted values.

        Examples
        --------
        >>> panel_pct = panel.percentile_rank(window=252)
        >>> panel_pct_tp = panel.percentile_rank(window=60, within='target_period')
        >>> df = panel_pct.to_dataframe()
        >>> print(df[['divergence', 'divergence_percentile']])
        """
        _WITHIN_VALUES = {"relative_horizon", "target_period", "month", None}
        if within not in _WITHIN_VALUES:
            raise ConfigurationError(
                f"Invalid within='{within}'. "
                f"Must be one of: {sorted(str(v) for v in _WITHIN_VALUES)}",
                parameter="within",
            )

        data_copy = self._data.copy()
        data_copy = data_copy.sort_values("observation_date")

        min_periods = min(30, max(1, window // 4))

        def _rolling_pct(series: pd.Series) -> pd.Series:
            return series.rolling(window=window, min_periods=min_periods).apply(
                lambda w: (w <= w.iloc[-1]).sum() / len(w) * 100, raw=False
            )

        if within is None or within == "relative_horizon":
            group_key = "relative_horizon"
        elif within == "target_period":
            group_key = "target_period"
        else:  # within == 'month'
            data_copy["_month_key"] = pd.PeriodIndex(
                data_copy["target_period"], freq="M"
            ).month
            group_key = "_month_key"

        data_copy["divergence_percentile"] = data_copy.groupby(
            _series_keys(data_copy, group_key)
        )["divergence"].transform(_rolling_pct)

        if "_month_key" in data_copy.columns:
            data_copy = data_copy.drop(columns=["_month_key"])

        data_copy = data_copy.sort_values(
            ["observation_date", "target_period"]
        ).reset_index(drop=True)

        return self._derive(data_copy)

    # ========================================================================
    # Cohort Methods
    # ========================================================================

    def as_cohorts(self) -> CohortCollection:
        """
        Return CohortCollection from the panel.

        Groups data by target_period and returns a CohortCollection for
        convergence analysis.

        Returns
        -------
        CohortCollection
            Collection of cohorts, one per target_period

        Raises
        ------
        ConfigurationError
            If the panel stacks more than one ``group`` series.
        ImportError
            If cohort module is not available
        """
        try:
            from py_signals.core.cohort import CohortCollection
        except ImportError as e:
            raise ImportError(
                "Cohort functionality not yet implemented. "
                "CohortCollection class is required."
            ) from e

        return CohortCollection.from_panel(self)

    def get_cohort(self, target_period: str) -> Cohort:
        """
        Return single Cohort for a specific target_period.

        Parameters
        ----------
        target_period : str
            The target period to extract as a cohort (e.g., "2025-03")

        Returns
        -------
        Cohort
            Single cohort for the specified target period

        Raises
        ------
        ImportError
            If cohort module is not available
        ConfigurationError
            If target_period not found in panel
        """
        try:
            from py_signals.core.cohort import Cohort
        except ImportError as e:
            raise ImportError(
                "Cohort functionality not yet implemented. " "Cohort class is required."
            ) from e

        if target_period not in self.target_periods:
            raise ConfigurationError(
                f"Target period '{target_period}' not found in panel. "
                f"Available: {self.target_periods}",
                parameter="target_period",
            )

        cohort_data = self._data[self._data["target_period"] == target_period].copy()

        return Cohort(target_period=target_period, data=cohort_data)

    # ========================================================================
    # Analysis Methods
    # ========================================================================

    def analyze_convergence(
        self,
        horizons: range | list[int] | None = None,
        metrics: list[str] | None = None,
        min_cohorts: int = 10,
        convergence_threshold: float = 0.5,
        *,
        absolute_threshold: float | None = None,
    ) -> Any:
        """
        Analyze convergence patterns across horizons.

        Parameters
        ----------
        horizons : range, list[int], or None, default None
            Horizons to analyze. If None, uses range(1, 7).
        metrics : list[str] or None, default None
            Reserved. Must be omitted (``None``); forwarding a value raises
            :class:`~py_signals.exceptions.ConfigurationError`.
        min_cohorts : int, default 10
            Minimum cohorts required for analysis.
        convergence_threshold : float, default 0.5
            **Absolute** settlement band in panel units. Prefer
            ``absolute_threshold=``.
        absolute_threshold : float, optional
            Preferred alias for ``convergence_threshold``.

        Returns
        -------
        ConvergenceAnalysis
            Analysis results with convergence metrics

        Examples
        --------
        >>> analysis = panel.analyze_convergence()
        >>> print(analysis.summary())
        """
        if horizons is None:
            horizons = range(1, 7)

        cohorts = self.as_cohorts()
        return cohorts.analyze_convergence(
            horizons=horizons,
            metrics=metrics,
            min_cohorts=min_cohorts,
            convergence_threshold=convergence_threshold,
            absolute_threshold=absolute_threshold,
        )

    def optimal_timing(
        self,
        objective: str = "convergence_ratio",
        entry_horizons: range | list[int] | None = None,
        exit_horizons: range | list[int | str] | None = None,
        **kwargs,
    ) -> Any:
        """
        Determine optimal entry/exit timing based on divergence patterns.

        Parameters
        ----------
        objective : str, default "convergence_ratio"
            Optimization objective: "convergence_ratio", "return", or "hit_rate".
            The legacy value "sharpe" is accepted but deprecated (maps to
            "convergence_ratio").
        entry_horizons : range or list[int], optional
            Horizons to consider for entry
        exit_horizons : range, list[int], or list[str], optional
            Horizons to consider for exit (may include ``"settlement"``)
        **kwargs
            Additional parameters passed to optimal_timing()

        Returns
        -------
        TimingAnalysis
            Optimal timing recommendations

        Examples
        --------
        >>> timing = panel.optimal_timing(objective="convergence_ratio")
        >>> print(f"Best horizon: M+{timing.best_horizon}")
        """
        from py_signals.analysis.timing import optimal_timing

        return optimal_timing(
            self,
            objective=objective,
            entry_horizons=entry_horizons,
            exit_horizons=exit_horizons,
            **kwargs,
        )

    def validate_signal(
        self,
        tests: list[str] | None = None,
        significance: float = 0.05,
    ) -> Any:
        """
        Validate signal quality with statistical tests.

        Parameters
        ----------
        tests : list[str] or None, default None
            Tests to run. Options: "cointegration", "predictive_power",
            "stability", "walk_forward". If None, runs all tests.
        significance : float, default 0.05
            Significance level for statistical tests.

        Returns
        -------
        ValidationResult
            Statistical test results

        Examples
        --------
        >>> validation = panel.validate_signal()
        >>> print(validation.summary())
        >>> if validation.overall_verdict.value == "valid":
        ...     print("Signal is statistically valid!")
        """
        from py_signals.analysis.validation import validate_signal

        return validate_signal(self, tests=tests, significance=significance)

    def explain_divergence(
        self,
        as_of: str | pd.Timestamp,
        target_period: str,
        model_type: str = "tree",
        **kwargs,
    ) -> Any:
        """
        Explain divergence drivers for a specific observation.

        Uses SHAP values to explain which features drive divergence.

        Parameters
        ----------
        as_of : str or pd.Timestamp
            The observation date
        target_period : str
            The target period
        model_type : str, default "tree"
            Model type for SHAP: "tree", "linear", or "kernel"
        **kwargs
            Additional parameters for explanation

        Returns
        -------
        ExplanationResult
            Detailed explanation of divergence drivers

        Examples
        --------
        >>> explanation = panel.explain_divergence("2025-01-15", "2025-03")
        >>> print(explanation.summary())
        """
        from py_signals.explanation import explain_divergence

        return explain_divergence(
            self,
            observation_date=as_of,
            target_period=target_period,
            model_type=model_type,
            **kwargs,
        )

    def assess_signal(
        self,
        target_period: str,
        *,
        as_of: str | pd.Timestamp | None = None,
        reference_price: float | None = None,
        regime_aware: bool = True,
        relative_threshold: float | None = None,
        absolute_threshold: float | None = None,
        convergence_threshold: float | None = None,
        pooling: str = "pooled",
        group: str | None = None,
    ) -> Any:
        """
        Assess signal quality for a specific observation.

        Provides a comprehensive assessment including recommendation,
        confidence level, and historical context.

        Parameters
        ----------
        target_period : str
            The target period
        as_of : str or pd.Timestamp, optional
            The observation date. Defaults to the latest date in the panel.
        reference_price : float, optional
            Reference price for normalising expected return and risk/reward.
            Defaults to the median forward_value in the panel.
        regime_aware : bool, default True
            When True, a recent CUSUM structural break downgrades confidence.
            Forwarded to :func:`py_signals.assessment.assess_signal`.
        relative_threshold, absolute_threshold, convergence_threshold
            Forwarded to :func:`py_signals.assessment.assess_signal`.
            ``relative_threshold`` is the Bayesian fraction; ``absolute_threshold``
            is the historical settlement band. ``convergence_threshold`` is a
            deprecated alias for ``relative_threshold`` only.
        group : str, optional
            Series to assess on a stacked panel. Required when the panel has
            more than one group; raises ``ConfigurationError`` otherwise or for
            an unknown group. See :func:`py_signals.assessment.assess_signal`.

        Returns
        -------
        AssessmentResult
            Signal quality assessment with recommendation

        Examples
        --------
        >>> assessment = panel.assess_signal("2025-03")
        >>> assessment = panel.assess_signal("2025-03", as_of="2025-01-15")
        >>> print(assessment.summary())
        """
        from py_signals.assessment import assess_signal

        return assess_signal(
            self,
            target_period=target_period,
            as_of=as_of,
            reference_price=reference_price,
            regime_aware=regime_aware,
            relative_threshold=relative_threshold,
            absolute_threshold=absolute_threshold,
            convergence_threshold=convergence_threshold,
            pooling=pooling,
            group=group,
        )

    def seasonal_metrics(
        self,
        freq: str = "month",
        value_col: str = "divergence",
    ) -> pd.DataFrame:
        """
        Compute aggregated divergence statistics by calendar period.

        Extracts the calendar period from the ``target_period`` column and
        groups the specified value column to produce summary statistics for
        each period bucket.

        Parameters
        ----------
        freq : str
            Aggregation frequency: ``'month'`` (1--12), ``'quarter'`` (1--4),
            or ``'season'`` (Winter, Spring, Summer, Fall).
        value_col : str
            Column to aggregate. Default ``'divergence'``.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ``period``, ``mean``, ``std``,
            ``median``, ``min``, ``max``, ``count``.

        Raises
        ------
        ConfigurationError
            If *freq* is not one of ``'month'``, ``'quarter'``, ``'season'``,
            or if *value_col* is not present in the panel.

        Examples
        --------
        >>> metrics = panel.seasonal_metrics(freq="month")
        >>> print(metrics)
        >>> metrics_q = panel.seasonal_metrics(freq="quarter")
        """
        valid_freqs = {"month", "quarter", "season"}
        if freq not in valid_freqs:
            raise ConfigurationError(
                f"Invalid freq '{freq}'. Must be one of: {sorted(valid_freqs)}",
                parameter="freq",
            )

        if value_col not in self._data.columns:
            raise ConfigurationError(
                f"Column '{value_col}' not found in panel. "
                f"Available columns: {list(self._data.columns)}",
                parameter="value_col",
            )

        df = self._data.copy()

        # Convert target_period (string like "2023-07") to PeriodIndex
        period_index = pd.PeriodIndex(df["target_period"], freq="M")

        if freq == "month":
            df["_period"] = period_index.month
        elif freq == "quarter":
            df["_period"] = period_index.quarter
        else:  # season
            season_map = {
                12: "Winter",
                1: "Winter",
                2: "Winter",
                3: "Spring",
                4: "Spring",
                5: "Spring",
                6: "Summer",
                7: "Summer",
                8: "Summer",
                9: "Fall",
                10: "Fall",
                11: "Fall",
            }
            df["_period"] = period_index.month.map(season_map)

        if _has_multiple_groups(df):
            agg = (
                df.groupby(["group", "_period"], sort=False)[value_col]
                .agg(["mean", "std", "median", "min", "max", "count"])
                .reset_index()
                .rename(columns={"_period": "period"})
            )
            if freq == "season":
                season_order = ["Winter", "Spring", "Summer", "Fall"]
                agg["period"] = pd.Categorical(
                    agg["period"], categories=season_order, ordered=True
                )
            return agg.sort_values(["group", "period"]).reset_index(drop=True)

        agg = (
            df.groupby("_period")[value_col]
            .agg(["mean", "std", "median", "min", "max", "count"])
            .reset_index()
            .rename(columns={"_period": "period"})
        )

        # Sort appropriately
        if freq == "season":
            season_order = ["Winter", "Spring", "Summer", "Fall"]
            agg["period"] = pd.Categorical(
                agg["period"], categories=season_order, ordered=True
            )
            agg = agg.sort_values("period").reset_index(drop=True)
        else:
            agg = agg.sort_values("period").reset_index(drop=True)

        return agg

    def deseasonalize(
        self,
        freq: str = "month",
        value_col: str = "divergence",
        out_col: str | None = None,
    ) -> DivergencePanel:
        """
        Remove the calendar-period seasonal mean from ``divergence``.

        For each row the seasonal mean (computed via :meth:`seasonal_metrics`)
        is subtracted from the specified value column, producing a new
        seasonality-adjusted column.  The original column is left unchanged.

        Parameters
        ----------
        freq : str, default ``'month'``
            Seasonal grouping: ``'month'``, ``'quarter'``, or ``'season'``.
            Passed directly to :meth:`seasonal_metrics`.
        value_col : str, default ``'divergence'``
            Column to deseasonalize.
        out_col : str or None, default None
            Name for the output column.  Defaults to
            ``'{value_col}_deseasonalized'``.

        Returns
        -------
        DivergencePanel
            New immutable DivergencePanel with an extra
            ``'{value_col}_deseasonalized'`` (or *out_col*) column.

        Raises
        ------
        ConfigurationError
            If *freq* is invalid or *value_col* is not present.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> from py_signals import DivergencePanel
        >>> dates = pd.date_range("2022-01-03", periods=240, freq="B")
        >>> rows = []
        >>> rng = np.random.default_rng(0)
        >>> for d in dates:
        ...     tp = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
        ...     fv = 50 + rng.standard_normal()
        ...     fw = fv + rng.standard_normal()
        ...     rows.append(dict(observation_date=d, target_period=tp,
        ...         relative_horizon=3, fundamental_value=fv,
        ...         forward_value=fw, divergence=fv - fw,
        ...         data_vintage=d, settlement_value=float("nan")))
        >>> panel = DivergencePanel(pd.DataFrame(rows))
        >>> deseas = panel.deseasonalize(freq="month")
        >>> "divergence_deseasonalized" in deseas.to_dataframe().columns
        True
        """
        if out_col is None:
            out_col = f"{value_col}_deseasonalized"

        # seasonal_metrics validates freq and value_col
        metrics = self.seasonal_metrics(freq=freq, value_col=value_col)

        data_copy = self._data.copy()

        # Extract the period key matching the freq grouping
        period_index = pd.PeriodIndex(data_copy["target_period"], freq="M")
        if freq == "month":
            period_key = period_index.month
        elif freq == "quarter":
            period_key = period_index.quarter
        else:  # season
            season_map = {
                12: "Winter",
                1: "Winter",
                2: "Winter",
                3: "Spring",
                4: "Spring",
                5: "Spring",
                6: "Summer",
                7: "Summer",
                8: "Summer",
                9: "Fall",
                10: "Fall",
                11: "Fall",
            }
            period_key = period_index.month.map(season_map)

        if _has_multiple_groups(data_copy):
            # Subtract this series' own calendar mean. A pooled mean would
            # pull a quiet series toward a louder one.
            keyed = data_copy.copy()
            keyed["_period"] = period_key
            means = keyed.groupby(["group", "_period"], sort=False)[
                value_col
            ].transform("mean")
            data_copy[out_col] = data_copy[value_col].to_numpy() - means.to_numpy()
            return self._derive(data_copy)

        seasonal_mean: dict = dict(zip(metrics["period"], metrics["mean"], strict=True))
        seasonal_mean_series = pd.Series(period_key).map(seasonal_mean)
        data_copy[out_col] = data_copy[value_col].values - seasonal_mean_series.values

        return self._derive(data_copy)

    def seasonal_z_score(
        self,
        window: int = 252,
        freq: str = "month",
    ) -> DivergencePanel:
        """
        Add a seasonality-aware z-score column (``divergence_seasonal_zscore``).

        First deseasonalizes divergence by removing the calendar-period mean
        (via :meth:`deseasonalize`), then computes a rolling z-score of the
        residual *within each calendar-period group* (equivalent to calling
        :meth:`z_score` with ``within='month'`` on the deseasonalized series).

        This is a convenience wrapper equivalent to::

            panel.deseasonalize(freq=freq).z_score(window=window, within='month')

        but the output column is named ``divergence_seasonal_zscore`` and both
        the deseasonalized intermediate and the z-score are returned on the same
        panel.

        Parameters
        ----------
        window : int, default 252
            Rolling window size in observations.
        freq : str, default ``'month'``
            Seasonal grouping passed to :meth:`deseasonalize`:
            ``'month'``, ``'quarter'``, or ``'season'``.

        Returns
        -------
        DivergencePanel
            New DivergencePanel with columns ``divergence_deseasonalized``
            and ``divergence_seasonal_zscore`` added.

        Raises
        ------
        ConfigurationError
            If *freq* is invalid.

        Examples
        --------
        >>> import pandas as pd, numpy as np
        >>> from py_signals import DivergencePanel
        >>> dates = pd.date_range("2022-01-03", periods=240, freq="B")
        >>> rows = []
        >>> rng = np.random.default_rng(1)
        >>> for d in dates:
        ...     tp = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
        ...     fv = 50 + rng.standard_normal()
        ...     fw = fv + rng.standard_normal()
        ...     rows.append(dict(observation_date=d, target_period=tp,
        ...         relative_horizon=3, fundamental_value=fv,
        ...         forward_value=fw, divergence=fv - fw,
        ...         data_vintage=d, settlement_value=float("nan")))
        >>> panel = DivergencePanel(pd.DataFrame(rows))
        >>> szp = panel.seasonal_z_score(window=60)
        >>> "divergence_seasonal_zscore" in szp.to_dataframe().columns
        True
        """
        deseas = self.deseasonalize(freq=freq, value_col="divergence")

        # Now z-score the deseasonalized column within the same calendar-period
        # groups.  Re-use the z_score logic on the temporary column by renaming.
        data_copy = deseas._data.copy()
        data_copy = data_copy.sort_values("observation_date")

        min_periods = min(30, max(1, window // 4))

        def _rolling_zscore(series: pd.Series) -> pd.Series:
            rm = series.rolling(window=window, min_periods=min_periods).mean()
            rs = series.rolling(window=window, min_periods=min_periods).std()
            with np.errstate(divide="ignore", invalid="ignore"):
                return (series - rm) / rs

        period_index = pd.PeriodIndex(data_copy["target_period"], freq="M")
        if freq == "month":
            data_copy["_szkey"] = period_index.month
        elif freq == "quarter":
            data_copy["_szkey"] = period_index.quarter
        else:
            season_map = {
                12: "Winter",
                1: "Winter",
                2: "Winter",
                3: "Spring",
                4: "Spring",
                5: "Spring",
                6: "Summer",
                7: "Summer",
                8: "Summer",
                9: "Fall",
                10: "Fall",
                11: "Fall",
            }
            data_copy["_szkey"] = period_index.month.map(season_map)

        data_copy["divergence_seasonal_zscore"] = data_copy.groupby(
            _series_keys(data_copy, "_szkey")
        )["divergence_deseasonalized"].transform(_rolling_zscore)

        data_copy = data_copy.drop(columns=["_szkey"])
        data_copy = data_copy.sort_values(
            ["observation_date", "target_period"]
        ).reset_index(drop=True)

        return self._derive(data_copy)

    # ========================================================================
    # Convenience / Aggregation Methods
    # ========================================================================

    def latest_observation(self) -> dict:
        """
        Return the most recent observation state.

        Provides a quick summary of the panel's latest point-in-time state,
        useful for assessment pipelines that need to identify the current
        observation before calling ``assess_signal``.

        Returns
        -------
        dict
            Latest observation state summary with keys:

            - ``observation_date`` : pd.Timestamp -- latest observation date
            - ``target_periods`` : list[str] -- target periods available at
              that date
            - ``nearest_target`` : str -- target period with smallest
              relative_horizon
            - ``nearest_horizon`` : int -- the smallest relative_horizon value
            - ``n_targets`` : int -- number of target periods at the latest
              date

        Raises
        ------
        InsufficientDataError
            If the panel is empty.

        Examples
        --------
        >>> state = panel.latest_observation()
        >>> print(state["observation_date"])
        >>> print(f"Nearest target: {state['nearest_target']} at M+{state['nearest_horizon']}")
        """
        if self.n_rows == 0:
            raise InsufficientDataError(
                "Cannot compute latest_observation on an empty panel."
            )

        df = self._data
        max_date = df["observation_date"].max()
        latest_df = df[df["observation_date"] == max_date]

        # Row with smallest relative_horizon
        nearest_row = latest_df.loc[latest_df["relative_horizon"].idxmin()]

        return {
            "observation_date": max_date,
            "target_periods": sorted(latest_df["target_period"].unique().tolist()),
            "nearest_target": nearest_row["target_period"],
            "nearest_horizon": int(nearest_row["relative_horizon"]),
            "n_targets": latest_df["target_period"].nunique(),
        }

    def by_target_period(self, value_col: str = "divergence") -> pd.DataFrame:
        """
        Aggregate divergence statistics by target period.

        Groups the panel by ``target_period`` and computes summary statistics
        for the specified value column.

        Parameters
        ----------
        value_col : str, default ``'divergence'``
            Column to aggregate.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ``target_period``, ``mean``, ``std``,
            ``median``, ``min``, ``max``, ``count``.

        Raises
        ------
        ConfigurationError
            If *value_col* is not present in the panel.

        Examples
        --------
        >>> stats = panel.by_target_period()
        >>> print(stats.head())
        >>> stats_pct = panel.by_target_period(value_col="divergence_zscore")
        """
        if value_col not in self._data.columns:
            raise ConfigurationError(
                f"Column '{value_col}' not found in panel. "
                f"Available columns: {list(self._data.columns)}",
                parameter="value_col",
            )

        agg = (
            self._data.groupby("target_period")[value_col]
            .agg(["mean", "std", "median", "min", "max", "count"])
            .reset_index()
        )
        agg = agg.sort_values("target_period").reset_index(drop=True)
        return agg

    # ========================================================================
    # Export Methods
    # ========================================================================

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export panel to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            Copy of the internal DataFrame

        Examples
        --------
        >>> df = panel.to_dataframe()
        >>> df.to_csv("divergence_panel.csv", index=False)
        """
        return self._data.copy()

    def to_xarray(self):
        """
        Export panel to an xarray Dataset.

        Pivots the long-format panel into a Dataset with dimensions
        ``(observation_date, target_period)`` and one data variable per numeric
        column (``divergence``, ``fundamental_value``, ``forward_value``,
        ``relative_horizon``, and ``settlement_value`` when present).

        Returns
        -------
        xr.Dataset
            Dataset with dims (observation_date, target_period).

        Raises
        ------
        ImportError
            If ``xarray`` is not installed.

        Examples
        --------
        >>> ds = panel.to_xarray()
        >>> ds["divergence"].sel(target_period="2024-06")
        """
        try:
            import xarray as xr  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "xarray is required for to_xarray(). "
                "Install it with: pip install xarray"
            ) from exc

        numeric_cols = [
            "divergence",
            "fundamental_value",
            "forward_value",
            "relative_horizon",
        ]
        if "settlement_value" in self._data.columns:
            numeric_cols.append("settlement_value")

        # Keep only cols that actually exist and have numeric dtype
        cols_present = [c for c in numeric_cols if c in self._data.columns]

        pivot_dict = {}
        for col in cols_present:
            pivoted = self._data.pivot_table(
                index="observation_date",
                columns="target_period",
                values=col,
                aggfunc="first",
            )
            pivot_dict[col] = xr.DataArray(
                pivoted.values,
                dims=["observation_date", "target_period"],
                coords={
                    "observation_date": pivoted.index.values,
                    "target_period": pivoted.columns.values,
                },
            )

        return xr.Dataset(pivot_dict)

    def to_csv(self, path: str | Path, **kwargs) -> None:
        """
        Export panel to CSV file.

        Parameters
        ----------
        path : str or Path
            Output file path
        **kwargs
            Additional arguments passed to pd.DataFrame.to_csv()

        Examples
        --------
        >>> panel.to_csv("output.csv")
        >>> panel.to_csv("output.csv", index=False, float_format="%.4f")
        """
        self._data.to_csv(path, **kwargs)

    def summary(self) -> str:
        """
        Generate a text summary of the panel.

        Returns
        -------
        str
            Multi-line summary string with key statistics

        Examples
        --------
        >>> print(panel.summary())
        DivergencePanel Summary
        =======================
        Rows: 1000
        Date range: 2024-01-01 to 2025-12-31
        ...
        """
        min_date, max_date = self.date_range
        n_obs_dates = self._data["observation_date"].nunique()
        n_targets = len(self.target_periods)
        horizons = self.horizons

        # Divergence statistics
        div_stats = self._data["divergence"].describe()

        # Settlement coverage
        n_settled = self._data["settlement_value"].notna().sum()
        pct_settled = (n_settled / self.n_rows * 100) if self.n_rows > 0 else 0

        summary_lines = [
            "DivergencePanel Summary",
            "=" * 60,
            f"Rows: {self.n_rows:,}",
            f"Observation Date Range: {min_date.date()} to {max_date.date()}",
            f"Unique Observation Dates: {n_obs_dates:,}",
            f"Unique Target Periods: {n_targets:,}",
            f"Horizons: {horizons}",
            "",
            "Divergence Statistics:",
            f"  Mean:  {div_stats['mean']:.4f}",
            f"  Std:   {div_stats['std']:.4f}",
            f"  Min:   {div_stats['min']:.4f}",
            f"  25%:   {div_stats['25%']:.4f}",
            f"  50%:   {div_stats['50%']:.4f}",
            f"  75%:   {div_stats['75%']:.4f}",
            f"  Max:   {div_stats['max']:.4f}",
            "",
            "Settlement Coverage:",
            f"  Settled: {n_settled:,} ({pct_settled:.1f}%)",
            f"  Pending: {self.n_rows - n_settled:,} ({100 - pct_settled:.1f}%)",
        ]

        # Add optional columns if present
        if "divergence_zscore" in self._data.columns:
            z_stats = self._data["divergence_zscore"].describe()
            summary_lines.extend(
                [
                    "",
                    "Z-Score Statistics:",
                    f"  Mean:  {z_stats['mean']:.4f}",
                    f"  Std:   {z_stats['std']:.4f}",
                ]
            )

        if "divergence_percentile" in self._data.columns:
            pct_stats = self._data["divergence_percentile"].describe()
            summary_lines.extend(
                [
                    "",
                    "Percentile Statistics:",
                    f"  Mean:  {pct_stats['mean']:.2f}",
                    f"  Std:   {pct_stats['std']:.2f}",
                ]
            )

        return "\n".join(summary_lines)

    # ========================================================================
    # Special Methods
    # ========================================================================

    def __repr__(self) -> str:
        """
        String representation of DivergencePanel.

        Returns
        -------
        str
            Brief string representation
        """
        min_date, max_date = self.date_range
        return (
            f"DivergencePanel(n_rows={self.n_rows:,}, "
            f"date_range={min_date.date()} to {max_date.date()}, "
            f"horizons={self.horizons})"
        )

    def __len__(self) -> int:
        """
        Get the number of rows.

        Returns
        -------
        int
            Number of rows
        """
        return self.n_rows

    def __eq__(self, other: object) -> bool:
        """
        Check equality with another DivergencePanel.

        Parameters
        ----------
        other : object
            Object to compare with

        Returns
        -------
        bool
            True if DataFrames are equal
        """
        if not isinstance(other, DivergencePanel):
            return False
        return self._data.equals(other._data)
