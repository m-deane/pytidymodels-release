"""
Regime detection step for time series preprocessing.

Uses the ruptures library for change point detection to identify
structural breaks / regime changes in time series data.
"""

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union, Callable

import numpy as np
import pandas as pd

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepDetectRegime:
    """Detect structural breaks / regime changes in time series.

    Uses the ruptures library for change point detection.
    Adds a categorical column indicating the regime for each observation.

    Parameters
    ----------
    columns : selector, optional
        Columns to analyze for regime changes. If None, uses all numeric columns.
    model : str, default="l2"
        Ruptures cost model: "l2", "l1", "rbf", "normal", "ar"
    n_bkps : int or None, default=None
        Number of breakpoints to detect. If None, uses penalty-based detection.
    penalty : float, default=3.0
        Penalty for penalty-based detection (used if n_bkps is None).
        Higher penalty = fewer breakpoints.
    min_size : int, default=10
        Minimum segment size between breakpoints.
    prefix : str, default="regime_"
        Prefix for output column names.
    date_column : str or None, default=None
        Date column for date-based breakpoint storage. If None, uses index positions.
    skip : bool, default=False
        Skip this step.
    id : str or None, default=None
        Unique identifier for this step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_detect_regime(
    ...     columns=['sales'],
    ...     model='l2',
    ...     n_bkps=3
    ... )
    """

    columns: Union[None, str, List[str], Callable] = None
    model: str = "l2"
    n_bkps: Optional[int] = None
    penalty: float = 3.0
    min_size: int = 10
    prefix: str = "regime_"
    date_column: Optional[str] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _breakpoints: Dict[str, List[int]] = field(default_factory=dict, init=False, repr=False)
    _breakpoint_dates: Dict[str, List] = field(default_factory=dict, init=False, repr=False)
    _training_length: int = field(default=0, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by detecting change points on training data.

        Parameters
        ----------
        data : pd.DataFrame
            Training data.
        training : bool
            Whether this is training data.

        Returns
        -------
        StepDetectRegime
            Prepared instance with breakpoints stored.
        """
        try:
            import ruptures as rpt
        except ImportError as exc:
            raise ImportError(
                "ruptures is required for step_detect_regime. "
                "Install it with: pip install ruptures"
            ) from exc
        from dataclasses import replace

        if self.skip or not training:
            return self

        # Resolve columns
        if self.columns is None:
            value_cols = resolve_step_columns(None, data)
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = resolve_selector(self.columns, data)
        else:
            value_cols = list(self.columns)

        if len(value_cols) == 0:
            warnings.warn("No columns to process in step_detect_regime")
            prepared = replace(self)
            prepared._selected_columns = []
            prepared._is_prepared = True
            return prepared

        breakpoints = {}
        breakpoint_dates = {}

        for col in value_cols:
            if col not in data.columns:
                continue

            series = data[col].dropna().values

            if len(series) < 2 * self.min_size:
                warnings.warn(
                    f"Insufficient data for regime detection in column '{col}' "
                    f"(need >= {2 * self.min_size} non-null values, got {len(series)})"
                )
                breakpoints[col] = []
                breakpoint_dates[col] = []
                continue

            try:
                # Select ruptures algorithm based on n_bkps
                algo = rpt.Pelt(model=self.model, min_size=self.min_size).fit(series)

                if self.n_bkps is not None:
                    # Use Binseg for known number of breakpoints
                    algo = rpt.Binseg(model=self.model, min_size=self.min_size).fit(series)
                    bkps = algo.predict(n_bkps=self.n_bkps)
                else:
                    # Penalty-based detection
                    bkps = algo.predict(pen=self.penalty)

                # Remove the last breakpoint (always == len(series) in ruptures)
                bkps = [b for b in bkps if b < len(series)]

                breakpoints[col] = bkps

                # Store breakpoint dates if date column available
                if self.date_column and self.date_column in data.columns:
                    dates = data[self.date_column]
                    if pd.api.types.is_datetime64_any_dtype(dates):
                        bp_dates = [dates.iloc[b] for b in bkps if b < len(dates)]
                    else:
                        try:
                            dates = pd.to_datetime(dates)
                            bp_dates = [dates.iloc[b] for b in bkps if b < len(dates)]
                        except Exception:
                            bp_dates = bkps
                    breakpoint_dates[col] = bp_dates
                else:
                    breakpoint_dates[col] = bkps

            except Exception as e:
                warnings.warn(f"Regime detection failed for column '{col}': {e}")
                breakpoints[col] = []
                breakpoint_dates[col] = []

        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._breakpoints = breakpoints
        prepared._breakpoint_dates = breakpoint_dates
        prepared._training_length = len(data)
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Assign regime labels based on stored breakpoints.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform.

        Returns
        -------
        pd.DataFrame
            DataFrame with regime columns added.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        result = data.copy()

        for col in self._selected_columns:
            if col not in self._breakpoints:
                continue

            bkps = self._breakpoints[col]
            feature_name = f"{self.prefix}{col}"

            if not bkps:
                # No breakpoints found - single regime
                result[feature_name] = "regime_1"
                continue

            # Assign regime labels based on breakpoint positions
            if (
                self.date_column
                and self.date_column in data.columns
                and self._breakpoint_dates.get(col)
            ):
                # Date-based assignment
                bp_dates = self._breakpoint_dates[col]
                dates = data[self.date_column]
                if not pd.api.types.is_datetime64_any_dtype(dates):
                    try:
                        dates = pd.to_datetime(dates)
                    except Exception:
                        dates = None

                if dates is not None and all(
                    isinstance(d, (pd.Timestamp, np.datetime64)) for d in bp_dates
                ):
                    labels = pd.Series("regime_1", index=data.index)
                    for i, bp_date in enumerate(bp_dates):
                        labels[dates >= bp_date] = f"regime_{i + 2}"
                    result[feature_name] = labels
                else:
                    # Fallback to index-based
                    result[feature_name] = self._assign_by_index(data, bkps)
            else:
                # Index-based assignment
                result[feature_name] = self._assign_by_index(data, bkps)

        return result

    def _assign_by_index(self, data: pd.DataFrame, bkps: List[int]) -> pd.Series:
        """Assign regime labels based on index positions.

        For new data that extends beyond training period, the last regime
        is extrapolated.
        """
        labels = pd.Series("regime_1", index=data.index)
        n = len(data)

        for i, bp in enumerate(bkps):
            if bp < n:
                labels.iloc[bp:] = f"regime_{i + 2}"
            # If bp >= n, all remaining data is in the previous regime
            # (extrapolate last regime for new data beyond training)

        return labels
