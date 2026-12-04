"""
VintagedForecast: Fundamental forecast with vintage discipline.

This module provides the core data structure for model forecasts with explicit
vintage tracking to prevent look-ahead bias in backtesting and signal generation.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import pandas as pd

from py_signals.exceptions import ConfigurationError
from py_signals.utils.horizon import _compute_relative_horizon
from py_signals.utils.product_types import VALID_PRODUCT_TYPES
from py_signals.utils.validation import (
    _rename_group_column,
    _validate_date_column,
    _validate_required_columns,
    _validate_vintage_integrity,
)

if TYPE_CHECKING:
    from pathlib import Path


class VintagedForecast:
    """
    Fundamental model forecast with vintage discipline.

    This class represents model forecasts with explicit vintage tracking to ensure
    no look-ahead bias. It enforces that data_vintage <= observation_date for all
    rows, ensuring data was available when decisions were made.

    The class supports three vintage layers:
    - data_vintage: When the underlying data became available
    - model_vintage: When the model was trained/fitted (optional)
    - forecast_timestamp: When the forecast was generated (optional)

    All transformations are immutable - methods return new VintagedForecast instances.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame with required columns: observation_date, data_vintage,
        target_period, value
    validate : bool, default True
        Whether to validate vintage integrity on construction

    Attributes
    ----------
    _data : pd.DataFrame
        Internal DataFrame with forecast data

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     'observation_date': ['2025-01-15', '2025-01-15', '2025-01-16'],
    ...     'data_vintage': ['2025-01-10', '2025-01-10', '2025-01-15'],
    ...     'target_period': ['2025-03', '2025-04', '2025-03'],
    ...     'value': [45.2, 46.8, 45.5]
    ... })
    >>> forecast = VintagedForecast.from_dataframe(df)
    >>> forecast.n_rows
    3
    >>> forecast.as_of('2025-01-15').n_rows
    2
    """

    # Required columns for all VintagedForecast instances
    REQUIRED_COLUMNS = ["observation_date", "data_vintage", "target_period", "value"]

    def __init__(
        self,
        data: pd.DataFrame,
        validate: bool = True,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        allow_look_ahead: bool = False,
        grouped: bool = False,
    ) -> None:
        """
        Initialize VintagedForecast.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame with forecast data
        validate : bool, default True
            Whether to validate vintage integrity
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            The type of product the forecast represents.

            * ``'outright'`` – a single-leg outright price (crude, gas, power …).
              All divergence methods (simple / percentage / log) are safe.
            * ``'spread'`` – a two-leg price differential (e.g. location spreads,
              calendar spreads).  The forward can cross zero, so *percentage* and
              *log* divergence are ill-defined.  ``align()`` will auto-steer those
              methods to ``'simple'`` and emit a :class:`UserWarning`.
            * ``'margin'`` – a processing margin or crack spread (e.g. refinery
              margin, spark spread).  Same zero-crossing risk as ``'spread'``.
        grouped : bool, default False
            Declare that the ``group`` column identifies the series (hub, region,
            product) each row belongs to, so :func:`align` matches within group.
            Set by ``group_col=`` in :meth:`from_dataframe`; a ``group`` column that
            is not declared this way is carried as an ordinary extra column and
            ignored by :func:`align`.

        Raises
        ------
        ConfigurationError
            If required columns are missing, invalid, or ``product_type`` is unknown
        VintageIntegrityError
            If vintage discipline is violated
        """
        if product_type not in VALID_PRODUCT_TYPES:
            raise ConfigurationError(
                f"Invalid product_type '{product_type}'. "
                f"Must be one of: {sorted(VALID_PRODUCT_TYPES)}",
                parameter="product_type",
            )

        if not validate and not allow_look_ahead:
            warnings.warn(
                "VintagedForecast(..., validate=False) skips vintage integrity "
                "checks and can admit look-ahead. Pass allow_look_ahead=True "
                "to acknowledge.",
                UserWarning,
                stacklevel=2,
            )

        # Validate required columns
        _validate_required_columns(
            data, self.REQUIRED_COLUMNS, context="VintagedForecast"
        )

        # Create a copy and normalize date columns
        df = data.copy()
        df["observation_date"] = _validate_date_column(
            df, "observation_date", context="VintagedForecast"
        )
        df["data_vintage"] = _validate_date_column(
            df, "data_vintage", context="VintagedForecast"
        )

        # Ensure target_period is string
        df["target_period"] = df["target_period"].astype(str)

        # Validate value column is numeric
        if not pd.api.types.is_numeric_dtype(df["value"]):
            try:
                df["value"] = pd.to_numeric(df["value"])
            except Exception as e:
                raise ConfigurationError(
                    f"Column 'value' cannot be converted to numeric: {e}",
                    parameter="value",
                ) from e

        # Normalise optional vintage columns to datetime first, so they can be
        # validated alongside data_vintage below.
        if "model_vintage" in df.columns:
            df["model_vintage"] = _validate_date_column(
                df, "model_vintage", context="VintagedForecast"
            )

        if "forecast_timestamp" in df.columns:
            df["forecast_timestamp"] = _validate_date_column(
                df, "forecast_timestamp", context="VintagedForecast"
            )

        # Validate vintage integrity across ALL three vintage layers present —
        # data_vintage, model_vintage, and forecast_timestamp must each be
        # <= observation_date (look-ahead prevention; see FINAL_SCOPING_DOCUMENT §2.3).
        if validate:
            for vintage_col in ("data_vintage", "model_vintage", "forecast_timestamp"):
                if vintage_col in df.columns:
                    _validate_vintage_integrity(
                        df,
                        observation_date_col="observation_date",
                        vintage_col=vintage_col,
                        raise_on_violation=True,
                        context=f"VintagedForecast ({vintage_col})",
                    )

        if grouped and "group" not in df.columns:
            raise ConfigurationError(
                "grouped=True needs a 'group' column", parameter="grouped"
            )

        # Store immutable copy
        self._data = df.copy()
        self._product_type: str = product_type
        self._grouped: bool = bool(grouped)

    @property
    def is_grouped(self) -> bool:
        """True when the ``group`` column was declared with ``group_col=``."""
        return self._grouped

    @property
    def product_type(self) -> str:
        """
        Product type of the forecast.

        Returns
        -------
        str
            One of ``'outright'``, ``'spread'``, or ``'margin'``.
        """
        return self._product_type

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        observation_date: str | None = None,
        target_period: str | None = None,
        value_col: str | None = None,
        data_vintage: str | None = None,
        data_vintage_lag: int | None = None,
        model_vintage: str | None = None,
        forecast_timestamp: str | None = None,
        validate: bool = True,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        allow_look_ahead: bool = False,
        group_col: str | None = None,
    ) -> VintagedForecast:
        """
        Create VintagedForecast from a pandas DataFrame.

        Column names are never inferred from content. Omitted mapping
        arguments use the canonical names ``observation_date``,
        ``target_period``, ``value``, and ``data_vintage``.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with forecast data
        observation_date : str, optional
            Column name for observation date. If None, uses 'observation_date'.
        target_period : str, optional
            Column name for target period. If None, uses 'target_period'.
        value_col : str, optional
            Column name for forecast value. If None, uses 'value'.
        data_vintage : str, optional
            Column name for data vintage date. If None, uses 'data_vintage'.
            Mutually exclusive with data_vintage_lag.
        data_vintage_lag : int, optional
            Number of days to lag observation_date to compute data_vintage.
            Mutually exclusive with data_vintage.
            Example: data_vintage_lag=5 means data_vintage = observation_date - 5 days.
        model_vintage : str, optional
            Column name for model vintage date. If provided, includes model vintage.
        forecast_timestamp : str, optional
            Column name for when the forecast was generated. Maps to the internal
            ``forecast_timestamp`` column used for vintage discipline checks.
        validate : bool, default True
            Whether to validate vintage integrity
        group_col : str, optional
            Column naming the series (for example a hub, region or product) each row
            belongs to. It is stored as ``group`` in :meth:`to_dataframe`, and
            :func:`align` then matches forecasts to forwards within each group.
            ``None`` (default) leaves the data ungrouped.

        Returns
        -------
        VintagedForecast
            New VintagedForecast instance

        Raises
        ------
        ConfigurationError
            If required columns are missing or invalid
        VintageIntegrityError
            If vintage discipline is violated and validate=True
        ValueError
            If both data_vintage and data_vintage_lag are specified

        Examples
        --------
        Using default column names:

        >>> df = pd.DataFrame({
        ...     'observation_date': ['2025-01-15'],
        ...     'data_vintage': ['2025-01-10'],
        ...     'target_period': ['2025-03'],
        ...     'value': [45.2]
        ... })
        >>> forecast = VintagedForecast.from_dataframe(df)

        Using column mapping:

        >>> df = pd.DataFrame({
        ...     'forecast_date': ['2025-01-15'],
        ...     'delivery_month': ['2025-03'],
        ...     'fair_value': [45.2],
        ...     'data_as_of': ['2025-01-10']
        ... })
        >>> forecast = VintagedForecast.from_dataframe(
        ...     df,
        ...     observation_date='forecast_date',
        ...     target_period='delivery_month',
        ...     value_col='fair_value',
        ...     data_vintage='data_as_of'
        ... )

        Using computed vintage lag:

        >>> df = pd.DataFrame({
        ...     'forecast_date': ['2025-01-15'],
        ...     'delivery_month': ['2025-03'],
        ...     'fair_value': [45.2]
        ... })
        >>> forecast = VintagedForecast.from_dataframe(
        ...     df,
        ...     observation_date='forecast_date',
        ...     target_period='delivery_month',
        ...     value_col='fair_value',
        ...     data_vintage_lag=5  # data_vintage = observation_date - 5 days
        ... )
        """
        # Check mutual exclusivity
        if data_vintage is not None and data_vintage_lag is not None:
            raise ValueError(
                "Cannot specify both data_vintage and data_vintage_lag. "
                "Use data_vintage to specify an existing column, or "
                "data_vintage_lag to compute vintage from observation_date."
            )

        # Create a copy to modify
        result_df = _rename_group_column(
            df.copy(), group_col, context="VintagedForecast"
        )

        # Column mapping - rename columns to standard names
        obs_col = observation_date or "observation_date"
        target_col = target_period or "target_period"
        val_col = value_col or "value"
        vintage_col = data_vintage or "data_vintage"

        # Rename observation_date column
        if obs_col != "observation_date":
            if obs_col not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{obs_col}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="observation_date",
                )
            result_df = result_df.rename(columns={obs_col: "observation_date"})

        # Rename target_period column
        if target_col != "target_period":
            if target_col not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{target_col}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="target_period",
                )
            result_df = result_df.rename(columns={target_col: "target_period"})

        # Rename value column
        if val_col != "value":
            if val_col not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{val_col}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="value_col",
                )
            result_df = result_df.rename(columns={val_col: "value"})

        # Handle data_vintage - either from column or computed from lag
        if data_vintage_lag is not None:
            # Compute data_vintage from observation_date - lag
            if "observation_date" not in result_df.columns:
                raise ConfigurationError(
                    "observation_date column required to compute data_vintage from lag",
                    parameter="data_vintage_lag",
                )
            obs_dates = pd.to_datetime(result_df["observation_date"])
            result_df["data_vintage"] = obs_dates - pd.Timedelta(days=data_vintage_lag)
        elif vintage_col != "data_vintage":
            # Rename existing column
            if vintage_col not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{vintage_col}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="data_vintage",
                )
            result_df = result_df.rename(columns={vintage_col: "data_vintage"})

        # Handle optional model_vintage column
        if model_vintage is not None:
            if model_vintage not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{model_vintage}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="model_vintage",
                )
            result_df = result_df.rename(columns={model_vintage: "model_vintage"})

        # Handle optional forecast_timestamp column mapping
        if forecast_timestamp is not None:
            if forecast_timestamp not in result_df.columns:
                raise ConfigurationError(
                    f"Column '{forecast_timestamp}' not found in DataFrame. "
                    f"Available columns: {list(result_df.columns)}",
                    parameter="forecast_timestamp",
                )
            if forecast_timestamp != "forecast_timestamp":
                result_df = result_df.rename(
                    columns={forecast_timestamp: "forecast_timestamp"}
                )

        return cls(
            data=result_df,
            validate=validate,
            product_type=product_type,
            allow_look_ahead=allow_look_ahead,
            grouped=group_col is not None,
        )

    @classmethod
    def from_long_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        observation_date: str,
        target_period: str,
        value_col: str,
        data_vintage: str | None = None,
        data_vintage_lag: int | None = None,
        model_vintage: str | None = None,
        forecast_timestamp: str | None = None,
        validate: bool = True,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        group_col: str | None = None,
    ) -> VintagedForecast:
        """
        Build a VintagedForecast from a single long-format DataFrame.

        This convenience constructor is identical to :meth:`from_dataframe` but
        requires all column-name mapping parameters explicitly (no *None* defaults
        that silently fall back to canonical names).  It is the recommended
        onboarding path when your DataFrame has non-standard column names.

        Parameters
        ----------
        df : pd.DataFrame
            Long-format DataFrame where each row is one (observation, target) pair.
        observation_date : str
            Column name for the date the observation was made.
        target_period : str
            Column name for the delivery / settlement period (e.g., ``'2025-03'``).
        value_col : str
            Column name for the fundamental forecast value.
        data_vintage : str, optional
            Column name for the data vintage date.  Mutually exclusive with
            ``data_vintage_lag``.  If neither is supplied the column must already
            be named ``'data_vintage'`` in *df*.
        data_vintage_lag : int, optional
            Number of days to lag ``observation_date`` to derive ``data_vintage``.
            Mutually exclusive with ``data_vintage``.
        model_vintage : str, optional
            Column name for optional model-vintage date.
        forecast_timestamp : str, optional
            Column name for optional forecast-generation timestamp.
        validate : bool, default True
            Whether to run vintage-integrity checks.
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            Type of underlying product.  ``'spread'`` and ``'margin'`` products
            can cross zero, so percentage/log divergence will be auto-steered to
            ``'simple'`` by :func:`align` with a :class:`UserWarning`.
        group_col : str, optional
            Column naming the series each row belongs to; stored as ``group``.
            See :meth:`from_dataframe`.

        Returns
        -------
        VintagedForecast
            New :class:`VintagedForecast` instance.

        Raises
        ------
        ConfigurationError
            If any of the explicitly named columns is absent from *df*, or if
            ``product_type`` is invalid.
        VintageIntegrityError
            If vintage discipline is violated and ``validate=True``.
        ValueError
            If both ``data_vintage`` and ``data_vintage_lag`` are supplied.

        Examples
        --------
        >>> import pandas as pd
        >>> from py_signals.core.vintaged_forecast import VintagedForecast
        >>> df = pd.DataFrame({
        ...     'forecast_date': ['2025-01-15', '2025-01-16'],
        ...     'delivery_month': ['2025-03', '2025-03'],
        ...     'fair_value': [45.2, 45.5],
        ...     'data_as_of': ['2025-01-10', '2025-01-15'],
        ... })
        >>> fc = VintagedForecast.from_long_dataframe(
        ...     df,
        ...     observation_date='forecast_date',
        ...     target_period='delivery_month',
        ...     value_col='fair_value',
        ...     data_vintage='data_as_of',
        ... )
        >>> fc.n_rows
        2
        """
        return cls.from_dataframe(
            df,
            observation_date=observation_date,
            target_period=target_period,
            value_col=value_col,
            data_vintage=data_vintage,
            data_vintage_lag=data_vintage_lag,
            model_vintage=model_vintage,
            forecast_timestamp=forecast_timestamp,
            validate=validate,
            product_type=product_type,
            group_col=group_col,
        )

    @classmethod
    def from_csv(
        cls,
        filepath: str | Path,
        *,
        observation_date: str | None = None,
        target_period: str | None = None,
        value_col: str | None = None,
        data_vintage: str | None = None,
        data_vintage_lag: int | None = None,
        model_vintage: str | None = None,
        forecast_timestamp: str | None = None,
        validate: bool = True,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        **read_csv_kwargs,
    ) -> VintagedForecast:
        """
        Create VintagedForecast from a CSV file.

        Reads the CSV file and delegates to from_dataframe() with the supplied
        column-mapping parameters, enabling flexible CSV schemas.

        Parameters
        ----------
        filepath : str or Path
            Path to CSV file
        observation_date : str, optional
            Column name for observation date. If None, uses 'observation_date'.
        target_period : str, optional
            Column name for target period. If None, uses 'target_period'.
        value_col : str, optional
            Column name for forecast value. If None, uses 'value'.
        data_vintage : str, optional
            Column name for data vintage date. If None, uses 'data_vintage'.
            Mutually exclusive with data_vintage_lag.
        data_vintage_lag : int, optional
            Number of days to lag observation_date to compute data_vintage.
            Mutually exclusive with data_vintage.
        model_vintage : str, optional
            Column name for model vintage date.
        validate : bool, default True
            Whether to validate vintage integrity
        **read_csv_kwargs
            Additional keyword arguments passed to pd.read_csv

        Returns
        -------
        VintagedForecast
            New VintagedForecast instance

        Raises
        ------
        ConfigurationError
            If file cannot be read or required columns are missing
        VintageIntegrityError
            If vintage discipline is violated and validate=True

        Examples
        --------
        >>> forecast = VintagedForecast.from_csv('forecasts.csv')
        >>> forecast = VintagedForecast.from_csv(
        ...     'data.csv',
        ...     observation_date='forecast_date',
        ...     target_period='delivery_month',
        ...     value_col='fair_value',
        ...     data_vintage_lag=5,
        ...     sep=';',
        ... )
        """
        try:
            df = pd.read_csv(filepath, **read_csv_kwargs)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to read CSV file '{filepath}': {e}"
            ) from e

        return cls.from_dataframe(
            df,
            observation_date=observation_date,
            target_period=target_period,
            value_col=value_col,
            data_vintage=data_vintage,
            data_vintage_lag=data_vintage_lag,
            model_vintage=model_vintage,
            forecast_timestamp=forecast_timestamp,
            validate=validate,
            product_type=product_type,
        )

    @property
    def observation_dates(self) -> pd.Series:
        """
        Get all observation dates in the forecast.

        Returns
        -------
        pd.Series
            Series of observation dates
        """
        return self._data["observation_date"].copy()

    @property
    def target_periods(self) -> pd.Series:
        """
        Get all target periods in the forecast.

        Returns
        -------
        pd.Series
            Series of target period strings
        """
        return self._data["target_period"].copy()

    @property
    def values(self) -> pd.Series:
        """
        Get all forecast values.

        Returns
        -------
        pd.Series
            Series of forecast values
        """
        return self._data["value"].copy()

    @property
    def n_rows(self) -> int:
        """
        Get the number of rows in the forecast.

        Returns
        -------
        int
            Number of forecast rows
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

    def as_of(self, date: str | pd.Timestamp) -> VintagedForecast:
        """
        Filter forecast to a point-in-time view.

        Returns only rows where observation_date <= date, enforcing the
        time-travel discipline that we only see data available at that time.

        Parameters
        ----------
        date : str or pd.Timestamp
            The point-in-time date

        Returns
        -------
        VintagedForecast
            New VintagedForecast instance filtered to the specified date

        Raises
        ------
        ConfigurationError
            If date cannot be parsed

        Examples
        --------
        >>> forecast = VintagedForecast.from_dataframe(df)
        >>> pit_forecast = forecast.as_of('2025-01-15')
        >>> pit_forecast.n_rows <= forecast.n_rows
        True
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
        return VintagedForecast(
            data=filtered_df,
            validate=False,
            product_type=self._product_type,
            allow_look_ahead=True,
            grouped=self._grouped,
        )

    def at_target(self, period: str) -> VintagedForecast:
        """
        Filter forecast to a specific target period.

        Returns only rows where target_period matches the specified period.

        Parameters
        ----------
        period : str
            The target period to filter (e.g., '2025-03')

        Returns
        -------
        VintagedForecast
            New VintagedForecast instance filtered to the specified target period

        Examples
        --------
        >>> forecast = VintagedForecast.from_dataframe(df)
        >>> march_forecast = forecast.at_target('2025-03')
        """
        filtered_df = self._data[self._data["target_period"] == period].copy()

        # Return new instance, skipping validation since data is already validated
        return VintagedForecast(
            data=filtered_df,
            validate=False,
            product_type=self._product_type,
            allow_look_ahead=True,
            grouped=self._grouped,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export forecast to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            Copy of the internal DataFrame

        Examples
        --------
        >>> forecast = VintagedForecast.from_dataframe(df)
        >>> exported_df = forecast.to_dataframe()
        >>> isinstance(exported_df, pd.DataFrame)
        True
        """
        return self._data.copy()

    def summary(self) -> str:
        """
        Generate a text summary of the forecast.

        Returns
        -------
        str
            Multi-line summary string with key statistics

        Examples
        --------
        >>> forecast = VintagedForecast.from_dataframe(df)
        >>> print(forecast.summary())
        VintagedForecast Summary
        ========================
        Rows: 3
        ...
        """
        min_date, max_date = self.date_range
        unique_targets = self._data["target_period"].nunique()
        unique_obs_dates = self._data["observation_date"].nunique()

        # Value statistics
        value_stats = self._data["value"].describe()

        # Compute relative horizons
        horizons = [
            _compute_relative_horizon(row["observation_date"], row["target_period"])
            for _, row in self._data.iterrows()
        ]
        horizon_series = pd.Series(horizons)

        summary_lines = [
            "VintagedForecast Summary",
            "=" * 60,
            f"Rows: {self.n_rows:,}",
            f"Observation Date Range: {min_date.date()} to {max_date.date()}",
            f"Unique Observation Dates: {unique_obs_dates:,}",
            f"Unique Target Periods: {unique_targets:,}",
            "",
            "Value Statistics:",
            f"  Mean: {value_stats['mean']:.4f}",
            f"  Std:  {value_stats['std']:.4f}",
            f"  Min:  {value_stats['min']:.4f}",
            f"  25%:  {value_stats['25%']:.4f}",
            f"  50%:  {value_stats['50%']:.4f}",
            f"  75%:  {value_stats['75%']:.4f}",
            f"  Max:  {value_stats['max']:.4f}",
            "",
            "Horizon Distribution (months to settlement):",
            f"  Min:  {horizon_series.min():,}",
            f"  Mean: {horizon_series.mean():.2f}",
            f"  Max:  {horizon_series.max():,}",
        ]

        # Add optional vintage columns if present
        if "model_vintage" in self._data.columns:
            n_unique_model = self._data["model_vintage"].nunique()
            summary_lines.extend(
                [
                    "",
                    f"Model Vintages: {n_unique_model:,} unique",
                ]
            )

        if "forecast_timestamp" in self._data.columns:
            n_unique_ts = self._data["forecast_timestamp"].nunique()
            summary_lines.extend(
                [
                    "",
                    f"Forecast Timestamps: {n_unique_ts:,} unique",
                ]
            )

        # Vintage integrity check summary
        is_valid, violations = _validate_vintage_integrity(
            self._data,
            observation_date_col="observation_date",
            vintage_col="data_vintage",
            raise_on_violation=False,
        )
        summary_lines.extend(
            [
                "",
                f"Vintage Integrity: {'PASS' if is_valid else 'FAIL'}",
            ]
        )
        if not is_valid:
            summary_lines.append(f"  Violations: {len(violations):,}")

        return "\n".join(summary_lines)

    def __repr__(self) -> str:
        """
        String representation of VintagedForecast.

        Returns
        -------
        str
            Brief string representation
        """
        min_date, max_date = self.date_range
        return (
            f"VintagedForecast(n_rows={self.n_rows:,}, "
            f"date_range={min_date.date()} to {max_date.date()})"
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
        Check equality with another VintagedForecast.

        Parameters
        ----------
        other : object
            Object to compare with

        Returns
        -------
        bool
            True if DataFrames are equal
        """
        if not isinstance(other, VintagedForecast):
            return False
        return self._data.equals(other._data)
