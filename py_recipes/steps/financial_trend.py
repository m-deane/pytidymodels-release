"""
Financial trend indicators for time series feature engineering

Provides ADX (Average Directional Index) and related trend measures using pytimetk.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union
import pandas as pd

from py_recipes.steps._optional import require_package
from py_recipes.steps._panel_mixin import apply_by_group


@dataclass
class StepTrend:
    """
    Add financial trend indicators (ADX).

    Uses pytimetk to calculate trend strength measures for financial time series.
    Supports panel data with grouping by ticker/symbol.

    The ADX (Average Directional Index) measures trend strength regardless of direction.
    Values above 25 indicate a strong trend, below 20 indicate a weak or ranging market.

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close price column
        high_col: Name of high price column (required for ADX)
        low_col: Name of low price column (required for ADX)
        group_col: Optional grouping column (e.g., ticker symbol for panel data)
        adx: Whether to calculate ADX (default: True)
        adx_periods: ADX periods to calculate (default: [14])
        handle_na: How to handle NaN values ("keep", "drop", "fill_forward")
    """

    date_col: str
    close_col: str
    high_col: str
    low_col: str
    group_col: Optional[str] = None
    adx: bool = True
    adx_periods: Optional[Union[int, List[int]]] = field(default_factory=lambda: [14])
    handle_na: str = "keep"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepTrend":
        """
        Validate columns and prepare for baking.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepTrend with validated configuration
        """
        require_package("step_trend", "pytimetk")

        # Validate required columns
        required = [self.date_col, self.close_col, self.high_col, self.low_col]
        if self.group_col:
            required.append(self.group_col)

        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Validate handle_na parameter
        if self.handle_na not in ["keep", "drop", "fill_forward"]:
            raise ValueError(
                f"handle_na must be 'keep', 'drop', or 'fill_forward', got: {self.handle_na}"
            )

        # Convert single ADX period to list
        if isinstance(self.adx_periods, int):
            adx_periods = [self.adx_periods]
        else:
            adx_periods = self.adx_periods

        return PreparedStepTrend(
            date_col=self.date_col,
            close_col=self.close_col,
            high_col=self.high_col,
            low_col=self.low_col,
            group_col=self.group_col,
            adx=self.adx,
            adx_periods=adx_periods,
            handle_na=self.handle_na,
        )


@dataclass
class PreparedStepTrend:
    """
    Fitted trend calculation step.

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close price column
        high_col: Name of high price column
        low_col: Name of low price column
        group_col: Optional grouping column
        adx: Whether to calculate ADX
        adx_periods: ADX periods to calculate
        handle_na: How to handle NaN values
    """

    date_col: str
    close_col: str
    high_col: str
    low_col: str
    group_col: Optional[str]
    adx: bool
    adx_periods: Optional[List[int]]
    handle_na: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate trend indicators.

        Args:
            data: Data to transform

        Returns:
            DataFrame with trend indicator columns added
        """
        try:
            from pytimetk.finance import augment_adx
        except ImportError:
            raise ImportError(
                "pytimetk is required for financial trend indicators. "
                "Install with: pip install pytimetk"
            )

        result = data.copy()

        # Calculate ADX
        if self.adx and self.adx_periods is not None and len(self.adx_periods) > 0:
            if self.group_col:
                result = apply_by_group(
                    result,
                    self.group_col,
                    lambda x: augment_adx(
                        x,
                        date_column=self.date_col,
                        high_column=self.high_col,
                        low_column=self.low_col,
                        close_column=self.close_col,
                        periods=self.adx_periods,
                        reduce_memory=False,
                    ),
                )
            else:
                result = augment_adx(
                    result,
                    date_column=self.date_col,
                    high_column=self.high_col,
                    low_column=self.low_col,
                    close_column=self.close_col,
                    periods=self.adx_periods,
                    reduce_memory=False,
                )

        # Handle NaN values from lookback windows -- scoped to the columns this
        # step added, so pre-existing NaNs elsewhere in the frame (unrelated
        # features, forecast-horizon outcomes) are never dropped/filled.
        new_cols = [c for c in result.columns if c not in data.columns]
        if self.handle_na == "drop":
            if new_cols:
                result = result.dropna(subset=new_cols)
        elif self.handle_na == "fill_forward":
            if new_cols:
                result[new_cols] = result[new_cols].ffill()
        # "keep" does nothing

        return result
