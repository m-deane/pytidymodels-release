"""
Forecast decomposition visualizations for py-tidymodels.

Provides functions to visualize time series decomposition components
(trend, seasonal, residual) and model-native forecast components.
"""

import warnings
from typing import Optional

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    go = None
    make_subplots = None

from py_visualize.themes import apply_theme


def plot_decomposition(
    data: pd.DataFrame,
    value_col: str,
    date_column: Optional[str] = None,
    period: Optional[int] = None,
    model: str = "additive",
    method: str = "stl",
    title: Optional[str] = None,
    height: int = 800,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
    *,
    date_col: Optional[str] = None,
) -> "go.Figure":
    """Plot seasonal decomposition showing trend, seasonal, and residual components.

    Uses statsmodels seasonal_decompose or STL decomposition to break a time
    series into its components and plots them as 4 vertically-stacked subplots.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing the time series data.
    value_col : str
        Column name for the values to decompose.
    date_column : str, optional
        Column name for dates. If None, uses the DataFrame index.
    period : int, optional
        Seasonal period (e.g., 12 for monthly, 7 for daily with weekly
        seasonality). Auto-detected if None.
    model : str, default="additive"
        Decomposition model: "additive" or "multiplicative".
    method : str, default="stl"
        Decomposition method: "stl" (robust) or "classical".
    title : str, optional
        Plot title. If None, auto-generates.
    height : int, default=800
        Plot height in pixels.
    width : int, optional
        Plot width in pixels. If None, uses Plotly default.
    theme : str, default="emerald_dark"
        Theme to apply.
    date_col : str, optional
        Deprecated alias for ``date_column``. Emits :class:`DeprecationWarning`
        when used. Kept for back-compat with pre-v0.9.8 call sites.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with 4 subplots.

    Examples
    --------
    >>> from py_visualize import plot_decomposition
    >>> fig = plot_decomposition(df, value_col='sales', date_column='date', period=12)
    >>> fig.show()
    """
    if go is None:
        raise ImportError("plotly is required for visualization")

    # NB-F1: accept `date_col` as a deprecated alias for `date_column`.
    if date_column is not None and date_col is not None:
        raise TypeError(
            "plot_decomposition() received both `date_column` and `date_col`; "
            "pass only one (prefer `date_column`)."
        )
    if date_col is not None and date_column is None:
        warnings.warn(
            "`date_col` is deprecated; use `date_column` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        date_column = date_col
    # NOTE: both omitted is allowed — falls through to DataFrame index below.

    from statsmodels.tsa.seasonal import seasonal_decompose, STL

    # Get the series
    series = data[value_col].copy()

    # Get time axis
    if date_column is not None and date_column in data.columns:
        time_axis = data[date_column]
    elif isinstance(data.index, pd.DatetimeIndex):
        time_axis = data.index
    else:
        time_axis = np.arange(len(data))

    # Drop NaN for decomposition
    valid_mask = series.notna()
    series_clean = series[valid_mask]
    time_clean = time_axis[valid_mask] if hasattr(time_axis, "__getitem__") else time_axis

    # Auto-detect period if not provided
    if period is None:
        period = _detect_period(series_clean)

    if len(series_clean) < 2 * period:
        raise ValueError(
            f"Need at least {2 * period} observations for period={period}, "
            f"got {len(series_clean)}"
        )

    # Perform decomposition
    if method == "stl":
        stl_result = STL(series_clean, period=period, seasonal=13).fit()
        trend = stl_result.trend
        seasonal = stl_result.seasonal
        resid = stl_result.resid
    else:
        decomp = seasonal_decompose(
            series_clean, model=model, period=period, extrapolate_trend="freq"
        )
        trend = decomp.trend
        seasonal = decomp.seasonal
        resid = decomp.resid

    # Create subplots
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=["Observed", "Trend", "Seasonal", "Residual"],
    )

    # Plot observed
    fig.add_trace(
        go.Scatter(
            x=time_clean,
            y=series_clean.values,
            mode="lines",
            name="Observed",
            line=dict(width=1.5),
        ),
        row=1,
        col=1,
    )

    # Plot trend
    fig.add_trace(
        go.Scatter(
            x=time_clean,
            y=trend.values,
            mode="lines",
            name="Trend",
            line=dict(width=2),
        ),
        row=2,
        col=1,
    )

    # Plot seasonal
    fig.add_trace(
        go.Scatter(
            x=time_clean,
            y=seasonal.values,
            mode="lines",
            name="Seasonal",
            line=dict(width=1.5),
        ),
        row=3,
        col=1,
    )

    # Plot residual
    fig.add_trace(
        go.Scatter(
            x=time_clean,
            y=resid.values,
            mode="lines",
            name="Residual",
            line=dict(width=1),
        ),
        row=4,
        col=1,
    )

    # Add zero line to residual
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=4, col=1)

    # Update layout
    if title is None:
        title = f"Time Series Decomposition ({method.upper()}, {model})"

    fig.update_layout(
        title=title,
        height=height,
        width=width,
        showlegend=False,
    )

    fig = apply_theme(fig, theme)

    return fig


def plot_forecast_components(
    fit,
    data: Optional[pd.DataFrame] = None,
    title: Optional[str] = None,
    height: int = 700,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """Plot individual model components for models that expose them.

    Extracts and plots model-native components such as trend, seasonality,
    and residuals from fitted workflow objects.

    For ARIMA/SARIMAX: fitted values and residuals
    For other models: actual, fitted, and residual components

    Parameters
    ----------
    fit : WorkflowFit or ModelFit
        Fitted workflow or model object.
    data : pd.DataFrame, optional
        Data used for prediction. If None, uses training data from fit.
    title : str, optional
        Plot title. If None, auto-generates.
    height : int, default=700
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.
    theme : str, default="emerald_dark"
        Theme to apply.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure.

    Examples
    --------
    >>> from py_visualize import plot_forecast_components
    >>> fig = plot_forecast_components(fit)
    >>> fig.show()
    """
    if go is None:
        raise ImportError("plotly is required for visualization")

    # Extract outputs from fit
    outputs, coefficients, stats = fit.extract_outputs()

    # Find date column
    date_col = None
    for col in outputs.columns:
        if pd.api.types.is_datetime64_any_dtype(outputs[col]):
            date_col = col
            break

    if date_col is None and isinstance(outputs.index, pd.DatetimeIndex):
        time_axis = outputs.index
    elif date_col is not None:
        time_axis = outputs[date_col]
    else:
        time_axis = np.arange(len(outputs))

    # Identify available components
    has_actual = "actual" in outputs.columns
    has_fitted = "fitted" in outputs.columns
    has_residual = "residual" in outputs.columns
    has_forecast = "forecast" in outputs.columns

    # Determine number of subplots
    components = []
    if has_actual:
        components.append(("Actual vs Fitted", "actual", "fitted"))
    if has_fitted and not has_actual:
        components.append(("Fitted Values", None, "fitted"))
    if has_forecast:
        components.append(("Forecast", None, "forecast"))
    if has_residual:
        components.append(("Residuals", None, "residual"))

    if not components:
        raise ValueError("No plottable components found in fit outputs")

    n_subplots = len(components)

    fig = make_subplots(
        rows=n_subplots,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[c[0] for c in components],
    )

    row = 1
    for label, col1, col2 in components:
        if col1 and col1 in outputs.columns:
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=outputs[col1].values,
                    mode="lines",
                    name=col1.capitalize(),
                    line=dict(width=1.5),
                ),
                row=row,
                col=1,
            )

        if col2 and col2 in outputs.columns:
            fig.add_trace(
                go.Scatter(
                    x=time_axis,
                    y=outputs[col2].values,
                    mode="lines",
                    name=col2.capitalize(),
                    line=dict(width=1.5, dash="dot" if col1 else "solid"),
                ),
                row=row,
                col=1,
            )

        # Add zero line for residuals
        if col2 == "residual":
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=row, col=1)

        row += 1

    if title is None:
        title = "Forecast Components"

    fig.update_layout(
        title=title,
        height=height,
        width=width,
        showlegend=True,
    )

    fig = apply_theme(fig, theme)

    return fig


def _detect_period(series: pd.Series) -> int:
    """Auto-detect seasonal period using autocorrelation."""
    from statsmodels.tsa.stattools import acf

    try:
        nlags = min(len(series) // 2, 50)
        if nlags < 4:
            return 4

        acf_values = acf(series.values, nlags=nlags, fft=True)

        # Find first significant peak after lag 1
        for lag in range(2, len(acf_values)):
            if acf_values[lag] > 0.5:
                return lag

        # Default to common periods based on data length
        if len(series) >= 24:
            return 12
        elif len(series) >= 14:
            return 7
        else:
            return 4

    except Exception:
        return 12
