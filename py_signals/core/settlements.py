"""Settlement prices for completed delivery periods."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from py_signals.exceptions import ConfigurationError
from py_signals.utils.horizon import parse_period
from py_signals.utils.product_types import VALID_PRODUCT_TYPES
from py_signals.utils.validation import (
    _rename_group_column,
    _validate_required_columns,
)

if TYPE_CHECKING:
    pass


class Settlements:
    """
    Settlement prices for completed delivery periods.

    Supports revision tracking (preliminary vs final settlements) and provides
    immutable transformations for filtering and querying settlement data.

    Parameters
    ----------
    data : pd.DataFrame
        Internal DataFrame with columns: settlement_period, value
        Optionally: revision

    Attributes
    ----------
    _data : pd.DataFrame
        Internal storage of settlement data

    Examples
    --------
    >>> settlements = Settlements.from_dataframe(
    ...     df,
    ...     settlement_period="delivery_month",
    ...     value_col="settlement_price"
    ... )
    >>> settlement = settlements.get_settlement("2025-03")
    >>> print(settlement)
    45.67
    """

    def __init__(
        self,
        data: pd.DataFrame,
        product_type: Literal["outright", "spread", "margin"] = "outright",
        grouped: bool = False,
    ) -> None:
        """
        Initialize Settlements from internal DataFrame.

        Parameters
        ----------
        data : pd.DataFrame
            Processed settlement data
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            Type of underlying product.  ``'spread'`` and ``'margin'`` products
            can cross zero, so percentage/log divergence are ill-defined.
            :func:`align` will auto-steer those methods to ``'simple'`` with a
            :class:`UserWarning`.
        grouped : bool, default False
            Declare that the ``group`` column identifies the series each settlement
            belongs to, so :func:`align` merges on ``(group, target_period)``. Set by
            ``group_col=`` in :meth:`from_dataframe`.

        Notes
        -----
        Users should use from_dataframe() or from_csv() instead of this
        constructor directly.
        """
        if product_type not in VALID_PRODUCT_TYPES:
            raise ConfigurationError(
                f"Invalid product_type '{product_type}'. "
                f"Must be one of: {sorted(VALID_PRODUCT_TYPES)}",
                parameter="product_type",
            )
        if grouped and "group" not in data.columns:
            raise ConfigurationError(
                "grouped=True needs a 'group' column", parameter="grouped"
            )
        self._data = data.copy()
        self._product_type: str = product_type
        self._grouped: bool = bool(grouped)

    @property
    def is_grouped(self) -> bool:
        """True when the ``group`` column was declared with ``group_col=``."""
        return self._grouped

    @property
    def product_type(self) -> str:
        """
        Product type of the settlements.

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
        settlement_period: str,
        value_col: str,
        revision_col: str | None = None,
        use_revision: str = "final",
        product_type: Literal["outright", "spread", "margin"] = "outright",
        group_col: str | None = None,
    ) -> Settlements:
        """
        Create from pandas DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Source data containing settlement information
        settlement_period : str
            Column name for delivery/settlement period (e.g., "2025-03")
        value_col : str
            Column name for settlement price/value
        revision_col : str, optional
            Column name for revision number (for preliminary vs final settlements).
            If None, assumes all settlements are final.
        use_revision : str, default "final"
            Which revision to use when multiple exist:
            - "final": Use the highest revision number for each period
            - "first": Use the lowest revision number (preliminary)
            - Specific integer as string (e.g., "0", "1"): Use that revision
        product_type : {'outright', 'spread', 'margin'}, default 'outright'
            Type of underlying product.
        group_col : str, optional
            Column naming the series (for example a hub or region) each settlement
            belongs to, stored as ``group``. Periods must then be unique per
            ``(group, settlement_period)``, and revision selection runs within each
            group. :func:`align` merges grouped settlements on
            ``(group, target_period)``. ``None`` (default) means ungrouped
            settlements, which :func:`align` applies to every group.

        Returns
        -------
        Settlements
            New Settlements instance

        Raises
        ------
        ConfigurationError
            If required columns are missing
        ConfigurationError
            If use_revision is invalid
        ConfigurationError
            If settlement periods cannot be parsed

        Examples
        --------
        >>> df = pd.DataFrame({
        ...     "month": ["2025-01", "2025-02", "2025-03"],
        ...     "settlement": [42.5, 43.2, 44.1]
        ... })
        >>> settlements = Settlements.from_dataframe(
        ...     df,
        ...     settlement_period="month",
        ...     value_col="settlement"
        ... )

        With revisions:
        >>> df = pd.DataFrame({
        ...     "month": ["2025-01", "2025-01", "2025-02"],
        ...     "settlement": [42.0, 42.5, 43.2],
        ...     "revision": [0, 1, 1]
        ... })
        >>> settlements = Settlements.from_dataframe(
        ...     df,
        ...     settlement_period="month",
        ...     value_col="settlement",
        ...     revision_col="revision",
        ...     use_revision="final"
        ... )
        """
        required = [settlement_period, value_col]
        _validate_required_columns(df, required, context="Settlements DataFrame")
        df = _rename_group_column(df, group_col, context="Settlements DataFrame")
        keys = (
            ["group", "settlement_period"]
            if group_col is not None
            else ["settlement_period"]
        )

        if revision_col is not None:
            _validate_required_columns(
                df, [revision_col], context="Settlements DataFrame"
            )

        # Validate use_revision parameter
        valid_revisions = {"final", "first"}
        if use_revision not in valid_revisions:
            # Check if it's a numeric string
            try:
                int(use_revision)
            except ValueError:
                raise ConfigurationError(
                    f"use_revision must be 'final', 'first', or an integer string, "
                    f"got: {use_revision}",
                    parameter="use_revision",
                ) from None

        # Validate settlement periods can be parsed
        for period in df[settlement_period].unique():
            try:
                parse_period(str(period))
            except ValueError as e:
                raise ConfigurationError(
                    f"Cannot parse settlement period '{period}': {e}",
                    parameter="settlement_period",
                ) from e

        # Build internal DataFrame
        result_df = df[[settlement_period, value_col]].copy()
        result_df.columns = ["settlement_period", "value"]
        if group_col is not None:
            result_df.insert(0, "group", df["group"].to_numpy())

        if revision_col is not None:
            result_df["revision"] = df[revision_col]

            # Apply revision selection
            if use_revision == "final":
                # Keep highest revision for each period
                idx = result_df.groupby(keys)["revision"].idxmax()
                result_df = result_df.loc[idx].reset_index(drop=True)
            elif use_revision == "first":
                # Keep lowest revision for each period
                idx = result_df.groupby(keys)["revision"].idxmin()
                result_df = result_df.loc[idx].reset_index(drop=True)
            else:
                # Specific revision number
                target_revision = int(use_revision)
                result_df = result_df[
                    result_df["revision"] == target_revision
                ].reset_index(drop=True)

                if result_df.empty:
                    raise ConfigurationError(
                        f"No settlements found with revision={target_revision}",
                        parameter="use_revision",
                    )

            # Drop revision column after selection
            result_df = result_df.drop(columns=["revision"])
        else:
            # No revision tracking - ensure unique periods
            if result_df.duplicated(subset=keys).any():
                duplicates = result_df[result_df.duplicated(subset=keys, keep=False)][
                    "settlement_period"
                ].unique()
                raise ConfigurationError(
                    f"Duplicate settlement periods found without revision tracking: "
                    f"{list(duplicates)}. Either provide revision_col or ensure "
                    f"unique periods.",
                    parameter="settlement_period",
                )

        # Sort by period for consistent ordering
        result_df = result_df.sort_values(keys).reset_index(drop=True)

        return cls(result_df, product_type=product_type, grouped=group_col is not None)

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        settlement_period: str,
        value_col: str,
        revision_col: str | None = None,
        use_revision: str = "final",
        product_type: Literal["outright", "spread", "margin"] = "outright",
        **read_csv_kwargs,
    ) -> Settlements:
        """
        Load from CSV file.

        Parameters
        ----------
        path : str or Path
            Path to CSV file
        settlement_period : str
            Column name for settlement period
        value_col : str
            Column name for settlement value
        revision_col : str, optional
            Column name for revision number
        use_revision : str, default "final"
            Which revision to use: "final", "first", or specific number
        **read_csv_kwargs
            Additional arguments passed to pd.read_csv()

        Returns
        -------
        Settlements
            New Settlements instance

        Examples
        --------
        >>> settlements = Settlements.from_csv(
        ...     "settlements.csv",
        ...     settlement_period="month",
        ...     value_col="price"
        ... )
        """
        df = pd.read_csv(path, **read_csv_kwargs)
        return cls.from_dataframe(
            df,
            settlement_period=settlement_period,
            value_col=value_col,
            revision_col=revision_col,
            use_revision=use_revision,
            product_type=product_type,
        )

    @property
    def periods(self) -> pd.Index:
        """
        Unique settlement periods.

        Returns
        -------
        pd.Index
            Settlement periods in sorted order

        Examples
        --------
        >>> settlements.periods
        Index(['2025-01', '2025-02', '2025-03'], dtype='object')
        """
        return pd.Index(self._data["settlement_period"].values)

    @property
    def values(self) -> pd.Series:
        """
        Settlement values.

        Returns
        -------
        pd.Series
            Settlement values indexed by period

        Examples
        --------
        >>> settlements.values
        settlement_period
        2025-01    42.5
        2025-02    43.2
        2025-03    44.1
        Name: value, dtype: float64
        """
        return pd.Series(
            self._data["value"].values,
            index=self._data["settlement_period"].values,
            name="value",
        )

    @property
    def n_periods(self) -> int:
        """
        Number of settlement periods.

        Returns
        -------
        int
            Count of unique settlement periods

        Examples
        --------
        >>> settlements.n_periods
        3
        """
        return len(self._data)

    @property
    def n_rows(self) -> int:
        """
        Number of rows (alias for n_periods for API consistency).

        Returns
        -------
        int
            Count of rows in the internal DataFrame

        See Also
        --------
        n_periods : Primary property for settlement count
        """
        return len(self._data)

    @property
    def period_range(self) -> tuple[str, str]:
        """
        Range of settlement periods.

        Returns
        -------
        tuple[str, str]
            (earliest_period, latest_period)

        Examples
        --------
        >>> settlements.period_range
        ('2025-01', '2025-03')
        """
        periods = self._data["settlement_period"]
        return (periods.iloc[0], periods.iloc[-1])

    def get_settlement(self, period: str) -> float | None:
        """
        Get settlement value for a specific period.

        Parameters
        ----------
        period : str
            Settlement period (e.g., "2025-03")

        Returns
        -------
        float or None
            Settlement value if period exists, None otherwise

        Examples
        --------
        >>> settlements.get_settlement("2025-03")
        44.1
        >>> settlements.get_settlement("2025-12")
        None
        """
        if self._grouped:
            raise ConfigurationError(
                "get_settlement() is ambiguous for grouped settlements; filter "
                "to_dataframe() by its 'group' column instead",
                parameter="group_col",
            )
        # Validate period format
        try:
            parse_period(period)
        except ValueError:
            return None

        mask = self._data["settlement_period"] == period
        if mask.any():
            return float(self._data.loc[mask, "value"].iloc[0])
        return None

    def get(self, period: str) -> float | None:
        """
        Alias for get_settlement() for API compatibility.

        Parameters
        ----------
        period : str
            Settlement period (e.g., "2025-03")

        Returns
        -------
        float or None
            Settlement value if period exists, None otherwise

        See Also
        --------
        get_settlement : Main method with detailed documentation
        """
        return self.get_settlement(period)

    def is_settled(self, period: str) -> bool:
        """
        Check if a period has settled.

        Parameters
        ----------
        period : str
            Settlement period to check

        Returns
        -------
        bool
            True if period has a settlement value, False otherwise

        Examples
        --------
        >>> settlements.is_settled("2025-03")
        True
        >>> settlements.is_settled("2025-12")
        False
        """
        return self.get_settlement(period) is not None

    def to_dataframe(self) -> pd.DataFrame:
        """
        Export to pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: settlement_period, value

        Examples
        --------
        >>> df = settlements.to_dataframe()
        >>> df.head()
          settlement_period  value
        0           2025-01   42.5
        1           2025-02   43.2
        2           2025-03   44.1
        """
        return self._data.copy()

    def summary(self) -> str:
        """
        Generate text summary of settlements.

        Returns
        -------
        str
            Formatted summary string

        Examples
        --------
        >>> print(settlements.summary())
        Settlements Summary
        ===================
        Periods: 3
        Range: 2025-01 to 2025-03
        Values: min=42.50, max=44.10, mean=43.27
        """
        if self.n_periods == 0:
            return "Settlements Summary\n===================\nNo settlements available"

        values = self._data["value"]
        start, end = self.period_range

        summary_lines = [
            "Settlements Summary",
            "===================",
            f"Periods: {self.n_periods}",
            f"Range: {start} to {end}",
            f"Values: min={values.min():.2f}, max={values.max():.2f}, "
            f"mean={values.mean():.2f}",
        ]

        return "\n".join(summary_lines)

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"Settlements(n_periods={self.n_periods}, "
            f"range={self.period_range[0]} to {self.period_range[1]})"
        )

    def __len__(self) -> int:
        """Number of settlement periods."""
        return self.n_periods

    def __getitem__(self, period: str) -> float:
        """
        Get settlement value by period.

        Parameters
        ----------
        period : str
            Settlement period

        Returns
        -------
        float
            Settlement value

        Raises
        ------
        KeyError
            If period not found
        """
        value = self.get_settlement(period)
        if value is None:
            raise KeyError(f"No settlement found for period: {period}")
        return value
