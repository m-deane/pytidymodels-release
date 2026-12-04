"""
Financial volatility indicators for time series feature engineering

Provides ATR, Bollinger Bands, and other volatility measures using pytimetk.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Union
import pandas as pd

from py_recipes.steps._optional import require_package
from py_recipes.steps._panel_mixin import apply_by_group


@dataclass
class StepVolatility:
    """
    Add financial volatility indicators (ATR, Bollinger Bands).

    Uses pytimetk to calculate volatility measures for financial time series.
    Supports panel data with grouping by ticker/symbol.

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close price column
        high_col: Name of high price column (required for ATR)
        low_col: Name of low price column (required for ATR)
        group_col: Optional grouping column (e.g., ticker symbol for panel data)
        atr: Whether to calculate ATR (default: False, requires OHLC)
        atr_periods: ATR periods to calculate (default: [14])
        bbands: Whether to calculate Bollinger Bands (default: True)
        bbands_period: Bollinger Bands period (default: 20)
        bbands_std: Bollinger Bands standard deviations (default: 2)
        handle_na: How to handle NaN values ("keep", "drop", "fill_forward")
    """

    date_col: str
    close_col: str
    high_col: Optional[str] = None
    low_col: Optional[str] = None
    group_col: Optional[str] = None
    atr: bool = False
    atr_periods: Optional[Union[int, List[int]]] = field(default_factory=lambda: [14])
    bbands: bool = True
    bbands_period: int = 20
    bbands_std: float = 2.0
    handle_na: str = "keep"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepVolatility":
        """
        Validate columns and prepare for baking.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepVolatility with validated configuration
        """
        require_package("step_volatility", "pytimetk")

        # Validate required columns
        required = [self.date_col, self.close_col]
        if self.group_col:
            required.append(self.group_col)

        if self.atr:
            if self.high_col is None or self.low_col is None:
                raise ValueError("ATR requires high_col and low_col parameters")
            required.extend([self.high_col, self.low_col])

        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Validate handle_na parameter
        if self.handle_na not in ["keep", "drop", "fill_forward"]:
            raise ValueError(
                f"handle_na must be 'keep', 'drop', or 'fill_forward', got: {self.handle_na}"
            )

        # Convert single ATR period to list
        if isinstance(self.atr_periods, int):
            atr_periods = [self.atr_periods]
        else:
            atr_periods = self.atr_periods

        return PreparedStepVolatility(
            date_col=self.date_col,
            close_col=self.close_col,
            high_col=self.high_col,
            low_col=self.low_col,
            group_col=self.group_col,
            atr=self.atr,
            atr_periods=atr_periods,
            bbands=self.bbands,
            bbands_period=self.bbands_period,
            bbands_std=self.bbands_std,
            handle_na=self.handle_na,
        )


@dataclass
class PreparedStepVolatility:
    """
    Fitted volatility calculation step.

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close price column
        high_col: Name of high price column
        low_col: Name of low price column
        group_col: Optional grouping column
        atr: Whether to calculate ATR
        atr_periods: ATR periods to calculate
        bbands: Whether to calculate Bollinger Bands
        bbands_period: Bollinger Bands period
        bbands_std: Bollinger Bands standard deviations
        handle_na: How to handle NaN values
    """

    date_col: str
    close_col: str
    high_col: Optional[str]
    low_col: Optional[str]
    group_col: Optional[str]
    atr: bool
    atr_periods: Optional[List[int]]
    bbands: bool
    bbands_period: int
    bbands_std: float
    handle_na: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate volatility indicators.

        Args:
            data: Data to transform

        Returns:
            DataFrame with volatility indicator columns added
        """
        try:
            from pytimetk.finance import augment_atr, augment_bbands
        except ImportError:
            raise ImportError(
                "pytimetk is required for financial volatility indicators. "
                "Install with: pip install pytimetk"
            )

        result = data.copy()

        # Calculate Bollinger Bands
        if self.bbands:
            if self.group_col:
                result = apply_by_group(
                    result,
                    self.group_col,
                    lambda x: augment_bbands(
                        x,
                        date_column=self.date_col,
                        close_column=self.close_col,
                        periods=self.bbands_period,
                        std_dev=self.bbands_std,
                        reduce_memory=False,
                    ),
                )
            else:
                result = augment_bbands(
                    result,
                    date_column=self.date_col,
                    close_column=self.close_col,
                    periods=self.bbands_period,
                    std_dev=self.bbands_std,
                    reduce_memory=False,
                )

        # Calculate ATR
        if self.atr and self.atr_periods is not None and len(self.atr_periods) > 0:
            if self.group_col:
                result = apply_by_group(
                    result,
                    self.group_col,
                    lambda x: augment_atr(
                        x,
                        date_column=self.date_col,
                        high_column=self.high_col,
                        low_column=self.low_col,
                        close_column=self.close_col,
                        periods=self.atr_periods,
                        reduce_memory=False,
                    ),
                )
            else:
                result = augment_atr(
                    result,
                    date_column=self.date_col,
                    high_column=self.high_col,
                    low_column=self.low_col,
                    close_column=self.close_col,
                    periods=self.atr_periods,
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
