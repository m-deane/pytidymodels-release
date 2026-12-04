"""
Financial risk indicators for time series feature engineering

Provides Drawdown and Hurst Exponent measures using pytimetk.
"""

from dataclasses import dataclass
from typing import Optional
import pandas as pd

from py_recipes.steps._optional import require_package
from py_recipes.steps._panel_mixin import apply_by_group


@dataclass
class StepRisk:
    """
    Add financial risk indicators (Drawdown, Hurst Exponent).

    Uses pytimetk to calculate risk measures for financial time series.
    Supports panel data with grouping by ticker/symbol.

    Drawdown measures the decline from a historical peak. Maximum drawdown
    is a key risk metric for portfolio analysis.

    Hurst Exponent measures long-term memory in time series:
    - H < 0.5: Mean-reverting (anti-persistent)
    - H = 0.5: Random walk
    - H > 0.5: Trending (persistent)

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close/price column
        group_col: Optional grouping column (e.g., ticker symbol for panel data)
        drawdown: Whether to calculate drawdown (default: True)
        hurst: Whether to calculate Hurst exponent (default: False)
        hurst_window: Window size for Hurst calculation (default: 100)
        handle_na: How to handle NaN values ("keep", "drop", "fill_forward")
    """

    date_col: str
    close_col: str
    group_col: Optional[str] = None
    drawdown: bool = True
    hurst: bool = False
    hurst_window: int = 100
    handle_na: str = "keep"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepRisk":
        """
        Validate columns and prepare for baking.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepRisk with validated configuration
        """
        require_package("step_risk", "pytimetk")

        # Validate required columns
        required = [self.date_col, self.close_col]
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

        # Validate hurst window
        if self.hurst and self.hurst_window < 10:
            raise ValueError(f"hurst_window must be at least 10, got: {self.hurst_window}")

        return PreparedStepRisk(
            date_col=self.date_col,
            close_col=self.close_col,
            group_col=self.group_col,
            drawdown=self.drawdown,
            hurst=self.hurst,
            hurst_window=self.hurst_window,
            handle_na=self.handle_na,
        )


@dataclass
class PreparedStepRisk:
    """
    Fitted risk calculation step.

    Attributes:
        date_col: Name of date/time column
        close_col: Name of close/price column
        group_col: Optional grouping column
        drawdown: Whether to calculate drawdown
        hurst: Whether to calculate Hurst exponent
        hurst_window: Window size for Hurst calculation
        handle_na: How to handle NaN values
    """

    date_col: str
    close_col: str
    group_col: Optional[str]
    drawdown: bool
    hurst: bool
    hurst_window: int
    handle_na: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate risk indicators.

        Args:
            data: Data to transform

        Returns:
            DataFrame with risk indicator columns added
        """
        result = data.copy()

        # Calculate Drawdown
        if self.drawdown:
            try:
                from pytimetk.finance import augment_drawdown

                if self.group_col:
                    result = apply_by_group(
                        result,
                        self.group_col,
                        lambda x: augment_drawdown(
                            x,
                            date_column=self.date_col,
                            close_column=self.close_col,
                            reduce_memory=False,
                        ),
                    )
                else:
                    result = augment_drawdown(
                        result,
                        date_column=self.date_col,
                        close_column=self.close_col,
                        reduce_memory=False,
                    )
            except ImportError:
                raise ImportError(
                    "pytimetk is required for drawdown calculation. "
                    "Install with: pip install pytimetk"
                )

        # Calculate Hurst Exponent
        if self.hurst:
            try:
                from pytimetk.finance import augment_hurst_exponent

                if self.group_col:
                    result = apply_by_group(
                        result,
                        self.group_col,
                        lambda x: augment_hurst_exponent(
                            x,
                            date_column=self.date_col,
                            close_column=self.close_col,
                            window=self.hurst_window,
                            reduce_memory=False,
                        ),
                    )
                else:
                    result = augment_hurst_exponent(
                        result,
                        date_column=self.date_col,
                        close_column=self.close_col,
                        window=self.hurst_window,
                        reduce_memory=False,
                    )
            except ImportError:
                raise ImportError(
                    "pytimetk is required for Hurst exponent calculation. "
                    "Install with: pip install pytimetk"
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
