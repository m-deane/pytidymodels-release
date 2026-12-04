"""
Forward curve representation with roll convention handling.

This module provides the ForwardCurve class for managing forward/futures prices
with support for different roll conventions and exchange calendars.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from py_signals.exceptions import ConfigurationError
from py_signals.utils.horizon import _compute_relative_horizon
from py_signals.utils.product_types import VALID_PRODUCT_TYPES
from py_signals.utils.validation import (
    _rename_group_column,
    _validate_date_column,
    _validate_required_columns,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class ForwardCurve:
    """
    Represents forward/futures prices with roll convention handling.

    This class manages forward curve data with observation dates, target periods,
    and values. It supports multiple roll conventions for futures contracts and
    optional exchange calendar integration.

    Attributes
    ----------
    _data : DataFrame
        Internal storage with columns: observation_date, target_period, value
    _observation_date_col : str
        Name of observation date column
    _target_period_col : str
        Name of target period column
    _value_col : str
        Name of value column
    _roll_convention : str
        Roll convention label (metadata only): "last_business_day",
        "first_notice", or "custom". No settlement-date adjustment is applied.
    _calendar : str | None
        Optional exchange calendar identifier

    Examples
    --------
    >>> df = pd.DataFrame({
    ...     'date': ['2025-01-15', '2025-01-15', '2025-01-16'],
    ...     'contract': ['2025-03', '2025-04', '2025-03'],
    ...     'price': [75.50, 76.25, 75.75]
    ... })
    >>> curve = ForwardCurve.from_dataframe(
    ...     df,
    ...     observation_date='date',
    ...     target_period='contract',
    ...     value_col='price'
    ... )
    >>> print(curve.n_rows)
    3
    >>> curve_filtered = curve.as_of('2025-01-15')
    >>> print(curve_filtered.n_rows)
    2
    """

    VALID_ROLL_CONVENTIONS: set[str] = {
        "last_business_day",
        "first_notice",
        "custom",
    }

    def __init__(
        self,
        data: pd.DataFrame,
        observation_date_col: str,
        target_period_col: str,
        value_col: str,
        roll_convention: str = "last_business_day",
        calendar: str | None = None,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        grouped: bool = False,
    ) -> None:
        """
        Initialize a ForwardCurve instance.

        Parameters
        ----------
        data : DataFrame
            Data with observation dates, target periods, and values
        observation_date_col : str
            Column name for observation dates
        target_period_col : str
            Column name for target periods
        value_col : str
            Column name for values
        roll_convention : str, default "last_business_day"
            Roll convention label stored as **metadata only** (no settlement-date
            adjustment). One of: "last_business_day", "first_notice", "custom".
            Pre-filter input rows to the desired roll date before construction.
        calendar : str | None, default None
            Optional exchange calendar identifier
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            The type of product the forward curve represents.

            * ``'outright'`` – a single-leg price; all divergence methods are safe.
            * ``'spread'`` – a price differential that may cross zero; *percentage*
              and *log* divergence are ill-defined.  :func:`align` will auto-steer
              those methods to ``'simple'`` with a :class:`UserWarning`.
            * ``'margin'`` – a processing margin (crack, spark …); same behaviour
              as ``'spread'``.
        grouped : bool, default False
            Declare that the ``group`` column identifies the series each row belongs
            to, so :func:`align` matches within group. Set by ``group_col=`` in
            :meth:`from_dataframe`; an undeclared ``group`` column is an ordinary
            extra column that :func:`align` ignores.

        Raises
        ------
        ConfigurationError
            If roll_convention is invalid, product_type is invalid, or required
            columns are missing
        """
        if product_type not in VALID_PRODUCT_TYPES:
            raise ConfigurationError(
                f"Invalid product_type '{product_type}'. "
                f"Must be one of: {sorted(VALID_PRODUCT_TYPES)}",
                parameter="product_type",
            )

        if roll_convention not in self.VALID_ROLL_CONVENTIONS:
            raise ConfigurationError(
                f"Invalid roll_convention: '{roll_convention}'. "
                f"Must be one of: {sorted(self.VALID_ROLL_CONVENTIONS)}",
                parameter="roll_convention",
            )

        # roll_convention is stored for metadata/documentation purposes.
        # Settlement-date adjustment logic is out of scope for this library;
        # users should pre-filter their data to the desired roll date before
        # constructing a ForwardCurve.

        _validate_required_columns(
            data,
            [observation_date_col, target_period_col, value_col],
            context="ForwardCurve data",
        )

        # Store column names
        self._observation_date_col = observation_date_col
        self._target_period_col = target_period_col
        self._value_col = value_col
        self._roll_convention = roll_convention
        self._calendar = calendar
        self._product_type: str = product_type
        if grouped and "group" not in data.columns:
            raise ConfigurationError(
                "grouped=True needs a 'group' column", parameter="grouped"
            )
        self._grouped: bool = bool(grouped)

        # Create internal representation with standardized columns
        self._data = data.copy()

        # Validate and convert observation_date to datetime
        self._data[observation_date_col] = _validate_date_column(
            self._data,
            observation_date_col,
            context="ForwardCurve",
        )

        # Ensure target_period is string type
        self._data[target_period_col] = self._data[target_period_col].astype(str)

        # Sort by observation_date and target_period for consistent behavior
        self._data = self._data.sort_values(
            [observation_date_col, target_period_col]
        ).reset_index(drop=True)

    @property
    def is_grouped(self) -> bool:
        """True when the ``group`` column was declared with ``group_col=``."""
        return self._grouped

    @property
    def product_type(self) -> str:
        """
        Product type of the forward curve.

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
        observation_date: str,
        target_period: str,
        value_col: str,
        roll_convention: str = "last_business_day",
        calendar: str | None = None,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        group_col: str | None = None,
    ) -> ForwardCurve:
        """
        Create a ForwardCurve from a DataFrame.

        Parameters
        ----------
        df : DataFrame
            Input data
        observation_date : str
            Column name for observation dates
        target_period : str
            Column name for target periods (e.g., "2025-03")
        value_col : str
            Column name for forward/futures prices
        roll_convention : str, default "last_business_day"
            Roll convention label (**metadata only**): "last_business_day",
            "first_notice", "custom"
        calendar : str | None, default None
            Optional exchange calendar identifier (e.g., "NYMEX", "ICE")
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            Type of underlying product.  ``'spread'`` and ``'margin'`` products
            can cross zero, so percentage/log divergence will be auto-steered to
            ``'simple'`` by :func:`align`.
        group_col : str, optional
            Column naming the series (for example a hub or region) each row belongs
            to, stored as ``group``. :func:`align` then matches forwards to
            fundamentals within each group. ``None`` (default) leaves the curve
            ungrouped.

        Returns
        -------
        ForwardCurve
            New ForwardCurve instance

        Raises
        ------
        ConfigurationError
            If required columns are missing or roll_convention is invalid

        Examples
        --------
        >>> df = pd.DataFrame({
        ...     'date': ['2025-01-15', '2025-01-15'],
        ...     'contract': ['2025-03', '2025-04'],
        ...     'price': [75.50, 76.25]
        ... })
        >>> curve = ForwardCurve.from_dataframe(
        ...     df, observation_date='date', target_period='contract', value_col='price'
        ... )
        """
        return cls(
            data=_rename_group_column(df, group_col, context="ForwardCurve"),
            observation_date_col=observation_date,
            target_period_col=target_period,
            value_col=value_col,
            roll_convention=roll_convention,
            calendar=calendar,
            product_type=product_type,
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
        roll_convention: str = "last_business_day",
        calendar: str | None = None,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        group_col: str | None = None,
    ) -> ForwardCurve:
        """
        Build a ForwardCurve from a single long-format DataFrame.

        Convenience constructor that requires all column-name mapping parameters
        explicitly.  Equivalent to :meth:`from_dataframe` but without optional
        fallbacks, to reduce silent misconfigurations.

        Parameters
        ----------
        df : pd.DataFrame
            Long-format DataFrame where each row is one (observation date, target
            period) pair.
        observation_date : str
            Column name for the date the forward price was observed.
        target_period : str
            Column name for the delivery / settlement period (e.g., ``'2025-03'``).
        value_col : str
            Column name for the forward / futures price.
        roll_convention : str, default ``'last_business_day'``
            Roll convention label (**metadata only**): ``'last_business_day'``,
            ``'first_notice'``, or ``'custom'``.
        calendar : str | None, default None
            Optional exchange calendar identifier (e.g. ``'NYMEX'``, ``'ICE'``).
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            Type of underlying product.
        group_col : str, optional
            Column naming the series each row belongs to; stored as ``group``.
            See :meth:`from_dataframe`.

        Returns
        -------
        ForwardCurve
            New :class:`ForwardCurve` instance.

        Raises
        ------
        ConfigurationError
            If any named column is absent from *df* or ``product_type`` is invalid.

        Examples
        --------
        >>> import pandas as pd
        >>> from py_signals.core.forward_curve import ForwardCurve
        >>> df = pd.DataFrame({
        ...     'obs_date': ['2025-01-15', '2025-01-15'],
        ...     'delivery': ['2025-03', '2025-04'],
        ...     'px': [75.50, 76.25],
        ... })
        >>> curve = ForwardCurve.from_long_dataframe(
        ...     df,
        ...     observation_date='obs_date',
        ...     target_period='delivery',
        ...     value_col='px',
        ... )
        >>> curve.n_rows
        2
        """
        return cls.from_dataframe(
            df,
            observation_date=observation_date,
            target_period=target_period,
            value_col=value_col,
            roll_convention=roll_convention,
            calendar=calendar,
            product_type=product_type,
            group_col=group_col,
        )

    @classmethod
    def from_csv(
        cls,
        filepath: str | Path,
        observation_date: str,
        target_period: str,
        value_col: str,
        roll_convention: str = "last_business_day",
        calendar: str | None = None,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        **read_csv_kwargs,
    ) -> ForwardCurve:
        """
        Create a ForwardCurve from a CSV file.

        Parameters
        ----------
        filepath : str | Path
            Path to CSV file
        observation_date : str
            Column name for observation dates
        target_period : str
            Column name for target periods
        value_col : str
            Column name for values
        roll_convention : str, default "last_business_day"
            Roll convention label (**metadata only**) for futures
        calendar : str | None, default None
            Optional exchange calendar identifier
        **read_csv_kwargs
            Additional arguments passed to pd.read_csv()

        Returns
        -------
        ForwardCurve
            New ForwardCurve instance

        Raises
        ------
        ConfigurationError
            If file cannot be read or required columns are missing

        Examples
        --------
        >>> curve = ForwardCurve.from_csv(
        ...     'forward_prices.csv',
        ...     observation_date='date',
        ...     target_period='contract',
        ...     value_col='price'
        ... )
        """
        try:
            df = pd.read_csv(filepath, **read_csv_kwargs)
        except Exception as e:
            raise ConfigurationError(
                f"Failed to read CSV file '{filepath}': {e}"
            ) from e

        return cls.from_dataframe(
            df=df,
            observation_date=observation_date,
            target_period=target_period,
            value_col=value_col,
            roll_convention=roll_convention,
            calendar=calendar,
            product_type=product_type,
        )

    @property
    def observation_dates(self) -> pd.Series:
        """
        Get all observation dates.

        Returns
        -------
        Series
            Observation dates as datetime64

        Examples
        --------
        >>> dates = curve.observation_dates
        >>> print(dates.min(), dates.max())
        """
        return self._data[self._observation_date_col].copy()

    @property
    def target_periods(self) -> pd.Series:
        """
        Get all target periods.

        Returns
        -------
        Series
            Target periods as strings

        Examples
        --------
        >>> periods = curve.target_periods
        >>> print(periods.unique())
        """
        return self._data[self._target_period_col].copy()

    @property
    def values(self) -> pd.Series:
        """
        Get all values.

        Returns
        -------
        Series
            Forward/futures prices or values

        Examples
        --------
        >>> prices = curve.values
        >>> print(prices.mean(), prices.std())
        """
        return self._data[self._value_col].copy()

    @property
    def n_rows(self) -> int:
        """
        Get the number of rows in the forward curve.

        Returns
        -------
        int
            Number of rows

        Examples
        --------
        >>> print(f"Curve has {curve.n_rows} observations")
        """
        return len(self._data)

    @property
    def date_range(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """
        Get the date range of observations.

        Returns
        -------
        tuple[pd.Timestamp, pd.Timestamp]
            (min_date, max_date) of observation dates

        Examples
        --------
        >>> start, end = curve.date_range
        >>> print(f"Data from {start} to {end}")
        """
        dates = self.observation_dates
        return dates.min(), dates.max()

    @property
    def roll_convention(self) -> str:
        """
        Get the roll convention.

        Returns
        -------
        str
            Roll convention name
        """
        return self._roll_convention

    @property
    def calendar(self) -> str | None:
        """
        Get the exchange calendar identifier.

        Returns
        -------
        str | None
            Calendar identifier or None
        """
        return self._calendar

    def as_of(self, date: str | pd.Timestamp) -> ForwardCurve:
        """
        Filter to a point-in-time view.

        Returns only rows where observation_date <= date, matching
        :class:`VintagedForecast` and :class:`DivergencePanel` PIT semantics.

        Parameters
        ----------
        date : str | pd.Timestamp
            The point-in-time cutoff date

        Returns
        -------
        ForwardCurve
            New ForwardCurve instance with filtered data

        Raises
        ------
        ConfigurationError
            If the date cannot be converted to datetime

        Examples
        --------
        >>> curve_pit = curve.as_of('2025-01-15')
        >>> print(curve_pit.n_rows)
        """
        from py_signals.utils.datetime_helpers import align_timestamp_to_series_tz

        try:
            filter_date = align_timestamp_to_series_tz(
                pd.Timestamp(date), self._data[self._observation_date_col]
            )
        except Exception as e:
            raise ConfigurationError(
                f"Cannot convert date '{date}' to datetime: {e}",
                parameter="date",
            ) from e

        mask = self._data[self._observation_date_col] <= filter_date
        filtered_data = self._data[mask].copy()

        return ForwardCurve(
            data=filtered_data,
            observation_date_col=self._observation_date_col,
            target_period_col=self._target_period_col,
            value_col=self._value_col,
            roll_convention=self._roll_convention,
            calendar=self._calendar,
            product_type=self._product_type,
            grouped=self._grouped,
        )

    def at_target(self, period: str | Sequence[str]) -> ForwardCurve:
        """
        Filter to specific target period(s).

        This method returns a new ForwardCurve containing only rows with the
        specified target period(s). The transformation is immutable.

        Parameters
        ----------
        period : str | Sequence[str]
            Single period or list of periods to filter to (e.g., "2025-03")

        Returns
        -------
        ForwardCurve
            New ForwardCurve instance with filtered data

        Examples
        --------
        >>> curve_march = curve.at_target('2025-03')
        >>> curve_q1 = curve.at_target(['2025-01', '2025-02', '2025-03'])
        """
        if isinstance(period, str):
            periods = [period]
        else:
            periods = list(period)

        mask = self._data[self._target_period_col].isin(periods)
        filtered_data = self._data[mask].copy()

        return ForwardCurve(
            data=filtered_data,
            observation_date_col=self._observation_date_col,
            target_period_col=self._target_period_col,
            value_col=self._value_col,
            roll_convention=self._roll_convention,
            calendar=self._calendar,
            product_type=self._product_type,
            grouped=self._grouped,
        )

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export the forward curve to a DataFrame.

        Returns
        -------
        DataFrame
            Copy of internal data with all columns

        Examples
        --------
        >>> df = curve.to_dataframe()
        >>> df.to_csv('output.csv', index=False)
        """
        return self._data.copy()

    def summary(self) -> str:
        """
        Generate a text summary of the forward curve.

        Returns
        -------
        str
            Multi-line summary with key statistics

        Examples
        --------
        >>> print(curve.summary())
        ForwardCurve Summary
        ====================
        Observations: 100
        Date range: 2024-01-01 to 2025-12-31
        ...
        """
        n_obs_dates = self._data[self._observation_date_col].nunique()
        n_target_periods = self._data[self._target_period_col].nunique()
        min_date, max_date = self.date_range
        min_val = self.values.min()
        max_val = self.values.max()
        mean_val = self.values.mean()

        lines = [
            "ForwardCurve Summary",
            "=" * 50,
            f"Total rows: {self.n_rows}",
            f"Unique observation dates: {n_obs_dates}",
            f"Unique target periods: {n_target_periods}",
            f"Date range: {min_date.date()} to {max_date.date()}",
            f"Roll convention: {self._roll_convention}",
            f"Calendar: {self._calendar if self._calendar else 'None'}",
            "",
            "Value statistics:",
            f"  Min: {min_val:.4f}",
            f"  Max: {max_val:.4f}",
            f"  Mean: {mean_val:.4f}",
            "",
            "Sample target periods:",
            f"  {', '.join(self.target_periods.unique()[:5].tolist())}",
        ]

        return "\n".join(lines)

    def add_horizon_column(self, horizon_col: str = "horizon") -> ForwardCurve:
        """
        Add a relative horizon column to the forward curve.

        The horizon represents the number of months from observation date to
        target period (e.g., M+1, M+2).

        Parameters
        ----------
        horizon_col : str, default "horizon"
            Name for the new horizon column

        Returns
        -------
        ForwardCurve
            New ForwardCurve instance with horizon column added

        Examples
        --------
        >>> curve_with_horizon = curve.add_horizon_column()
        >>> df = curve_with_horizon.to_dataframe()
        >>> print(df[['observation_date', 'target_period', 'horizon']])
        """
        data_copy = self._data.copy()

        # Compute horizon for each row
        horizons = [
            _compute_relative_horizon(obs_date, target)
            for obs_date, target in zip(
                data_copy[self._observation_date_col],
                data_copy[self._target_period_col],
                strict=False,
            )
        ]

        data_copy[horizon_col] = horizons

        return ForwardCurve(
            data=data_copy,
            observation_date_col=self._observation_date_col,
            target_period_col=self._target_period_col,
            value_col=self._value_col,
            roll_convention=self._roll_convention,
            calendar=self._calendar,
            product_type=self._product_type,
            grouped=self._grouped,
        )

    def __repr__(self) -> str:
        """
        String representation of the ForwardCurve.

        Returns
        -------
        str
            String representation
        """
        return (
            f"ForwardCurve(n_rows={self.n_rows}, "
            f"date_range={self.date_range[0].date()}..{self.date_range[1].date()}, "
            f"roll_convention='{self._roll_convention}')"
        )

    def __len__(self) -> int:
        """
        Get the number of rows in the forward curve.

        Returns
        -------
        int
            Number of rows
        """
        return self.n_rows
