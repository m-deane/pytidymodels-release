"""Recipe.step_* front door: financial.

These methods are the public ``Recipe`` step API. They moved out of
``py_recipes/recipe.py`` with their names and signatures unchanged.
"""

from typing import TYPE_CHECKING, List, Optional, Union

if TYPE_CHECKING:
    from py_recipes.recipe import Recipe  # return type only; runtime import would cycle


class RecipeStepsFinancial:
    """``Recipe.step_*`` methods."""

    def step_volatility_ewm(
        self,
        return_col: str,
        span: int = 20,
        use_returns: bool = True,
        date_col: Optional[str] = None,
        group_col: Optional[str] = None,
        prefix: str = "vol_ewm_",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Calculate exponentially weighted moving volatility.

        Computes volatility using exponentially weighted moving average of squared returns,
        giving more weight to recent observations.

        Args:
            return_col: Column containing returns (or prices if use_returns=False)
            span: Span for exponential weighting (default: 20)
            use_returns: Whether input column is returns (True) or prices (False)
            date_col: Optional date/time column for ordering
            group_col: Optional grouping column for panel data
            prefix: Prefix for created columns (default: 'vol_ewm_')
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> rec = recipe().step_volatility_ewm('returns', span=20, date_col='date')
            >>> rec = recipe().step_volatility_ewm('price', use_returns=False, span=30)
        """
        from py_recipes.steps.financial_ml import StepVolatilityEWM

        return self.add_step(
            StepVolatilityEWM(
                return_col=return_col,
                span=span,
                use_returns=use_returns,
                date_col=date_col,
                group_col=group_col,
                prefix=prefix,
            )
        )

    def step_oscillators(
        self,
        date_col: str,
        close_col: str,
        group_col: Optional[str] = None,
        rsi_periods: Optional[Union[int, List[int]]] = None,
        macd: bool = True,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        stochastic: bool = False,
        stoch_period: int = 14,
        stoch_smooth_k: int = 3,
        high_col: Optional[str] = None,
        low_col: Optional[str] = None,
        handle_na: str = "keep",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Add financial oscillator indicators (RSI, MACD, Stochastic).

        Uses pytimetk to calculate momentum oscillators for financial time series.
        Supports panel data with grouping by ticker/symbol.

        Args:
            date_col: Name of date/time column
            close_col: Name of close price column
            group_col: Optional grouping column (e.g., ticker symbol for panel data)
            rsi_periods: RSI periods to calculate (default: [14]). Use None to skip RSI.
            macd: Whether to calculate MACD (default: True)
            macd_fast: MACD fast period (default: 12)
            macd_slow: MACD slow period (default: 26)
            macd_signal: MACD signal period (default: 9)
            stochastic: Whether to calculate Stochastic Oscillator (default: False)
            stoch_period: Stochastic period (default: 14)
            stoch_smooth_k: Stochastic %K smoothing (default: 3)
            high_col: High price column for Stochastic (required if stochastic=True)
            low_col: Low price column for Stochastic (required if stochastic=True)
            handle_na: How to handle NaN values - "keep", "drop", or "fill_forward"
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> # Basic RSI and MACD
            >>> rec = recipe().step_oscillators('date', 'close')
            >>>
            >>> # Custom RSI periods
            >>> rec = recipe().step_oscillators('date', 'close', rsi_periods=[7, 14, 21])
            >>>
            >>> # Panel data with multiple tickers
            >>> rec = recipe().step_oscillators('date', 'close', group_col='ticker')
            >>>
            >>> # With Stochastic Oscillator (requires OHLC data)
            >>> rec = recipe().step_oscillators(
            ...     'date', 'close',
            ...     high_col='high', low_col='low',
            ...     stochastic=True
            ... )
        """
        from py_recipes.steps.financial_oscillators import StepOscillators

        # Default RSI periods if not specified
        if rsi_periods is None:
            rsi_periods = [14]

        return self.add_step(
            StepOscillators(
                date_col=date_col,
                close_col=close_col,
                group_col=group_col,
                rsi_periods=rsi_periods,
                macd=macd,
                macd_fast=macd_fast,
                macd_slow=macd_slow,
                macd_signal=macd_signal,
                stochastic=stochastic,
                stoch_period=stoch_period,
                stoch_smooth_k=stoch_smooth_k,
                high_col=high_col,
                low_col=low_col,
                handle_na=handle_na,
            )
        )

    def step_volatility(
        self,
        date_col: str,
        close_col: str,
        high_col: Optional[str] = None,
        low_col: Optional[str] = None,
        group_col: Optional[str] = None,
        atr: bool = False,
        atr_periods: Optional[Union[int, List[int]]] = None,
        bbands: bool = True,
        bbands_period: int = 20,
        bbands_std: float = 2.0,
        handle_na: str = "keep",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Add financial volatility indicators (ATR, Bollinger Bands).

        Uses pytimetk to calculate volatility measures for financial time series.
        Supports panel data with grouping by ticker/symbol.

        Args:
            date_col: Name of date/time column
            close_col: Name of close price column
            high_col: Name of high price column (required for ATR)
            low_col: Name of low price column (required for ATR)
            group_col: Optional grouping column (e.g., ticker symbol for panel data)
            atr: Whether to calculate ATR (default: False, requires OHLC)
            atr_periods: ATR periods to calculate (default: [14])
            bbands: Whether to calculate Bollinger Bands (default: True)
            bbands_period: Bollinger Bands period (default: 20)
            bbands_std: Bollinger Bands standard deviations (default: 2.0)
            handle_na: How to handle NaN values - "keep", "drop", or "fill_forward"
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> # Basic Bollinger Bands
            >>> rec = recipe().step_volatility('date', 'close')
            >>>
            >>> # Custom Bollinger Bands parameters
            >>> rec = recipe().step_volatility('date', 'close', bbands_period=30, bbands_std=2.5)
            >>>
            >>> # ATR with OHLC data
            >>> rec = recipe().step_volatility(
            ...     'date', 'close',
            ...     high_col='high', low_col='low',
            ...     atr=True, atr_periods=[14, 21]
            ... )
            >>>
            >>> # Panel data with multiple tickers
            >>> rec = recipe().step_volatility('date', 'close', group_col='ticker')
        """
        from py_recipes.steps.financial_volatility import StepVolatility

        # Default ATR periods if not specified
        if atr_periods is None:
            atr_periods = [14]

        return self.add_step(
            StepVolatility(
                date_col=date_col,
                close_col=close_col,
                high_col=high_col,
                low_col=low_col,
                group_col=group_col,
                atr=atr,
                atr_periods=atr_periods,
                bbands=bbands,
                bbands_period=bbands_period,
                bbands_std=bbands_std,
                handle_na=handle_na,
            )
        )

    def step_trend(
        self,
        date_col: str,
        close_col: str,
        high_col: str,
        low_col: str,
        group_col: Optional[str] = None,
        adx: bool = True,
        adx_periods: Optional[Union[int, List[int]]] = None,
        handle_na: str = "keep",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
        """
        Add financial trend indicators (ADX).

        Uses pytimetk to calculate trend strength measures for financial time series.
        Supports panel data with grouping by ticker/symbol.

        The ADX (Average Directional Index) measures trend strength regardless of direction.
        Values above 25 indicate a strong trend, below 20 indicate a weak or ranging market.

        Args:
            date_col: Name of date/time column
            close_col: Name of close price column
            high_col: Name of high price column (required for ADX)
            low_col: Name of low price column (required for ADX)
            group_col: Optional grouping column (e.g., ticker symbol for panel data)
            adx: Whether to calculate ADX (default: True)
            adx_periods: ADX periods to calculate (default: [14])
            handle_na: How to handle NaN values - "keep", "drop", or "fill_forward"
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> # Basic ADX with default period
            >>> rec = recipe().step_trend('date', 'close', 'high', 'low')
            >>>
            >>> # Custom ADX periods
            >>> rec = recipe().step_trend('date', 'close', 'high', 'low', adx_periods=[7, 14, 21])
            >>>
            >>> # Panel data with multiple tickers
            >>> rec = recipe().step_trend('date', 'close', 'high', 'low', group_col='ticker')
        """
        from py_recipes.steps.financial_trend import StepTrend

        # Default ADX periods if not specified
        if adx_periods is None:
            adx_periods = [14]

        return self.add_step(
            StepTrend(
                date_col=date_col,
                close_col=close_col,
                high_col=high_col,
                low_col=low_col,
                group_col=group_col,
                adx=adx,
                adx_periods=adx_periods,
                handle_na=handle_na,
            )
        )

    def step_risk(
        self,
        date_col: str,
        close_col: str,
        group_col: Optional[str] = None,
        drawdown: bool = True,
        hurst: bool = False,
        hurst_window: int = 100,
        handle_na: str = "keep",
        skip: bool = False,
        id: Optional[str] = None,
    ) -> "Recipe":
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

        Args:
            date_col: Name of date/time column
            close_col: Name of close/price column
            group_col: Optional grouping column (e.g., ticker symbol for panel data)
            drawdown: Whether to calculate drawdown (default: True)
            hurst: Whether to calculate Hurst exponent (default: False)
            hurst_window: Window size for Hurst calculation (default: 100)
            handle_na: How to handle NaN values - "keep", "drop", or "fill_forward"
            skip: Skip this step
            id: Unique identifier

        Returns:
            Recipe with step added

        Examples:
            >>> # Basic drawdown calculation
            >>> rec = recipe().step_risk('date', 'close')
            >>>
            >>> # With Hurst exponent
            >>> rec = recipe().step_risk('date', 'close', hurst=True, hurst_window=60)
            >>>
            >>> # Panel data with multiple tickers
            >>> rec = recipe().step_risk('date', 'close', group_col='ticker')
        """
        from py_recipes.steps.financial_risk import StepRisk

        return self.add_step(
            StepRisk(
                date_col=date_col,
                close_col=close_col,
                group_col=group_col,
                drawdown=drawdown,
                hurst=hurst,
                hurst_window=hurst_window,
                handle_na=handle_na,
            )
        )
