"""
Residual diagnostic plots with Plotly

Interactive diagnostic visualizations for model validation.
"""

from typing import Optional, Union
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats


def plot_residuals(
    fit,  # Union[WorkflowFit, NestedWorkflowFit]
    plot_type: str = "all",
    split: str = "train",
    title: Optional[str] = None,
    height: int = 600,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Create residual diagnostic plots for model validation.

    Provides comprehensive diagnostic plots including residuals vs fitted,
    Q-Q plot, residuals over time, and histogram.

    Parameters
    ----------
    fit : WorkflowFit or NestedWorkflowFit
        Fitted workflow object
    plot_type : str, default="all"
        Type of plot to create:
        - "all": 2x2 grid with all diagnostics
        - "fitted": Residuals vs fitted values
        - "qq": Q-Q plot for normality
        - "time": Residuals vs time
        - "hist": Histogram of residuals
    split : str, default="train"
        Which data split to use for diagnostics:
        - "train": In-sample residuals (default, for classical model diagnostics)
        - "test": Out-of-sample residuals (requires a prior ``fit.evaluate(test)``)
        - "all": Combine both splits

        Use ``split="test"`` to diagnose generalisation behaviour without
        in-sample overfitting masking structural problems.  Pass
        ``split="all"`` when you want to visualise the full residual
        distribution across train + test in one panel.
    title : str, optional
        Plot title. If None, auto-generates title.
    height : int, default=600
        Plot height in pixels
    width : int, optional
        Plot width in pixels. If None, uses Plotly default.
    theme : str, default='emerald_dark'
        Theme to apply ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure

    Raises
    ------
    ValueError
        If *split* is not one of ``"train"``, ``"test"``, or ``"all"``.
    ValueError
        If the requested split is absent from the fit outputs.

    Examples
    --------
    >>> from py_workflows import workflow
    >>> from py_parsnip import linear_reg
    >>> from py_visualize import plot_residuals
    >>>
    >>> # Fit model and evaluate on held-out test set
    >>> wf = workflow().add_formula("sales ~ date").add_model(linear_reg())
    >>> fit = wf.fit(train).evaluate(test)
    >>>
    >>> # In-sample diagnostics (default)
    >>> fig = plot_residuals(fit)
    >>> fig.show()
    >>>
    >>> # Out-of-sample residuals — better picture of generalisation
    >>> fig_oos = plot_residuals(fit, split="test")
    >>> fig_oos.show()
    >>>
    >>> # Combined train + test in one panel
    >>> fig_all = plot_residuals(fit, split="all")
    >>> fig_all.show()
    >>>
    >>> # Or just Q-Q plot on test residuals
    >>> fig_qq = plot_residuals(fit, plot_type="qq", split="test")
    >>> fig_qq.show()
    """
    _VALID_SPLITS = {"train", "test", "all"}
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)!r}, got {split!r}")

    # Extract outputs from fit
    outputs, _, _ = fit.extract_outputs()

    if split == "all":
        selected = outputs.copy()
    else:
        selected = outputs[outputs["split"] == split].copy()

    if len(selected) == 0:
        if split == "test":
            raise ValueError(
                "No test-split data found in fit outputs. "
                "Call fit.evaluate(test_data) before using split='test'."
            )
        elif split == "train":
            raise ValueError("No training data found in fit outputs")
        else:
            raise ValueError(f"No data found for split={split!r}")

    # Keep backward-compat alias for the rest of the function body
    train_data = selected

    # Get residuals and fitted values
    residuals = train_data["residuals"].values
    fitted = train_data["fitted"].values

    # Q-Q standardization and the histogram's normal-curve overlay both divide
    # by the residual standard deviation. Constant residuals (a model that
    # fits the split perfectly) give std=0, and a single-row split gives
    # std=NaN under ddof=1 -- both silently produce all-NaN traces plus an
    # uncaught RuntimeWarning if left unchecked, instead of a clear error.
    if plot_type in ("qq", "hist", "all"):
        residual_std = np.std(residuals, ddof=1) if len(residuals) > 1 else np.nan
        if not np.isfinite(residual_std) or residual_std == 0:
            raise ValueError(
                f"Residuals for split={split!r} have zero or undefined variance "
                f"(std={residual_std!r}, n={len(residuals)}), so plot_type={plot_type!r} "
                "cannot standardize them for a Q-Q plot / normal-distribution overlay. "
                "This happens when the model fits the split perfectly (constant "
                "residuals) or the split has only one row. Use plot_type='fitted' or "
                "'time' instead, which do not require residual variance."
            )

    # Handle time variable (if present)
    if "date" in train_data.columns:
        time_var = train_data["date"].values
        time_label = "Date"
    else:
        time_var = np.arange(len(residuals))
        time_label = "Observation"

    # Route to appropriate plot function
    if plot_type == "all":
        return _plot_all_diagnostics(
            residuals, fitted, time_var, time_label, title, height, width, theme
        )
    elif plot_type == "fitted":
        return _plot_residuals_vs_fitted(residuals, fitted, title, height, width, theme)
    elif plot_type == "qq":
        return _plot_qq(residuals, title, height, width, theme)
    elif plot_type == "time":
        return _plot_residuals_vs_time(residuals, time_var, time_label, title, height, width, theme)
    elif plot_type == "hist":
        return _plot_histogram(residuals, title, height, width, theme)
    else:
        raise ValueError(
            f"Unknown plot_type: {plot_type}. Must be one of: 'all', 'fitted', 'qq', 'time', 'hist'"
        )


def _plot_all_diagnostics(
    residuals: np.ndarray,
    fitted: np.ndarray,
    time_var: np.ndarray,
    time_label: str,
    title: Optional[str],
    height: int,
    width: Optional[int],
    theme: str,
) -> go.Figure:
    """Create 2x2 grid with all diagnostic plots."""
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Residuals vs Fitted",
            "Q-Q Plot",
            f"Residuals vs {time_label}",
            "Histogram of Residuals",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
    )

    # 1. Residuals vs Fitted
    fig.add_trace(
        go.Scatter(
            x=fitted,
            y=residuals,
            mode="markers",
            marker=dict(size=6, color="#f59e0b"),  # Amber for residuals
            showlegend=False,
            hovertemplate="Fitted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="#ef4444", row=1, col=1)  # Red

    # Add LOWESS smoothing line
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess

        smoothed = lowess(residuals, fitted, frac=0.3)
        fig.add_trace(
            go.Scatter(
                x=smoothed[:, 0],
                y=smoothed[:, 1],
                mode="lines",
                line=dict(color="#ef4444", width=2),  # Red
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    except ImportError:
        pass  # Skip smoothing if statsmodels not available

    # 2. Q-Q Plot - Proper implementation with standardized quantiles
    # Calculate proper Q-Q plot quantiles
    n = len(residuals)
    theoretical_quantiles = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    sample_quantiles = np.sort(residuals)

    # Standardize residuals for proper Q-Q comparison
    sample_mean = np.mean(residuals)
    sample_std = np.std(residuals, ddof=1)
    standardized_quantiles = (sample_quantiles - sample_mean) / sample_std

    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=standardized_quantiles,
            mode="markers",
            marker=dict(size=6, color="#f59e0b"),  # Amber
            showlegend=False,
            hovertemplate="Theoretical: %{x:.2f}<br>Standardized: %{y:.2f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # Add proper Q-Q reference line (y = x for standardized data)
    qq_range = max(
        abs(theoretical_quantiles.min()),
        abs(theoretical_quantiles.max()),
        abs(standardized_quantiles.min()),
        abs(standardized_quantiles.max()),
    )
    fig.add_trace(
        go.Scatter(
            x=[-qq_range, qq_range],
            y=[-qq_range, qq_range],
            mode="lines",
            line=dict(color="#ef4444", dash="dash"),  # Red
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )

    # 3. Residuals vs Time
    fig.add_trace(
        go.Scatter(
            x=time_var,
            y=residuals,
            mode="markers+lines",
            marker=dict(size=6, color="#f59e0b"),  # Amber
            line=dict(color="#f59e0b", width=1, dash="dot"),
            showlegend=False,
            hovertemplate=f"{time_label}: %{{x}}<br>Residual: %{{y:.2f}}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="#ef4444", row=2, col=1)  # Red

    # 4. Histogram
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            marker_color="#f59e0b",  # Amber
            showlegend=False,
            hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
        ),
        row=2,
        col=2,
    )

    # Add normal distribution overlay
    x_range = np.linspace(residuals.min(), residuals.max(), 100)
    normal_curve = stats.norm.pdf(x_range, residuals.mean(), residuals.std())
    # Scale to match histogram
    normal_curve_scaled = normal_curve * len(residuals) * (residuals.max() - residuals.min()) / 30

    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=normal_curve_scaled,
            mode="lines",
            line=dict(color="#ef4444", width=2),  # Red
            showlegend=False,
            hoverinfo="skip",
        ),
        row=2,
        col=2,
    )

    # Update axes labels
    fig.update_xaxes(title_text="Fitted Values", row=1, col=1)
    fig.update_yaxes(title_text="Residuals", row=1, col=1)

    fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2)
    fig.update_yaxes(title_text="Standardized Quantiles", row=1, col=2)

    fig.update_xaxes(title_text=time_label, row=2, col=1)
    fig.update_yaxes(title_text="Residuals", row=2, col=1)

    fig.update_xaxes(title_text="Residuals", row=2, col=2)
    fig.update_yaxes(title_text="Frequency", row=2, col=2)

    # Update layout
    layout_config = {
        "title": title or "Residual Diagnostics",
        "height": height,
        "showlegend": False,
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    # Apply theme
    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def _plot_residuals_vs_fitted(
    residuals: np.ndarray,
    fitted: np.ndarray,
    title: Optional[str],
    height: int,
    width: Optional[int],
    theme: str,
) -> go.Figure:
    """Create residuals vs fitted values plot."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fitted,
            y=residuals,
            mode="markers",
            marker=dict(size=8, color="#f59e0b"),  # Amber
            hovertemplate="Fitted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
        )
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="#ef4444")  # Red

    # Add LOWESS smoothing
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess

        smoothed = lowess(residuals, fitted, frac=0.3)
        fig.add_trace(
            go.Scatter(
                x=smoothed[:, 0],
                y=smoothed[:, 1],
                mode="lines",
                line=dict(color="#ef4444", width=2),  # Red
                name="LOWESS Smooth",
            )
        )
    except ImportError:
        pass

    layout_config = {
        "title": title or "Residuals vs Fitted Values",
        "xaxis_title": "Fitted Values",
        "yaxis_title": "Residuals",
        "height": height,
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    # Apply theme
    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def _plot_qq(
    residuals: np.ndarray, title: Optional[str], height: int, width: Optional[int], theme: str
) -> go.Figure:
    """Create Q-Q plot for normality check."""
    fig = go.Figure()

    # Calculate proper Q-Q plot quantiles
    n = len(residuals)
    theoretical_quantiles = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    sample_quantiles = np.sort(residuals)

    # Standardize residuals for proper Q-Q comparison
    sample_mean = np.mean(residuals)
    sample_std = np.std(residuals, ddof=1)
    standardized_quantiles = (sample_quantiles - sample_mean) / sample_std

    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=standardized_quantiles,
            mode="markers",
            marker=dict(size=8, color="#f59e0b"),  # Amber
            name="Standardized Quantiles",
            hovertemplate="Theoretical: %{x:.2f}<br>Standardized: %{y:.2f}<extra></extra>",
        )
    )

    # Add proper Q-Q reference line (y = x for standardized data)
    qq_range = max(
        abs(theoretical_quantiles.min()),
        abs(theoretical_quantiles.max()),
        abs(standardized_quantiles.min()),
        abs(standardized_quantiles.max()),
    )
    fig.add_trace(
        go.Scatter(
            x=[-qq_range, qq_range],
            y=[-qq_range, qq_range],
            mode="lines",
            line=dict(color="#ef4444", dash="dash", width=2),  # Red
            name="Normal Line",
        )
    )

    layout_config = {
        "title": title or "Normal Q-Q Plot",
        "xaxis_title": "Theoretical Quantiles",
        "yaxis_title": "Sample Quantiles",
        "height": height,
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    # Apply theme
    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def _plot_residuals_vs_time(
    residuals: np.ndarray,
    time_var: np.ndarray,
    time_label: str,
    title: Optional[str],
    height: int,
    width: Optional[int],
    theme: str,
) -> go.Figure:
    """Create residuals vs time plot."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=time_var,
            y=residuals,
            mode="markers+lines",
            marker=dict(size=8, color="#f59e0b"),  # Amber
            line=dict(color="#f59e0b", width=1, dash="dot"),
            hovertemplate=f"{time_label}: %{{x}}<br>Residual: %{{y:.2f}}<extra></extra>",
        )
    )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="#ef4444")  # Red

    layout_config = {
        "title": title or f"Residuals vs {time_label}",
        "xaxis_title": time_label,
        "yaxis_title": "Residuals",
        "height": height,
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    # Apply theme
    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def _plot_histogram(
    residuals: np.ndarray, title: Optional[str], height: int, width: Optional[int], theme: str
) -> go.Figure:
    """Create histogram of residuals."""
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            marker_color="#f59e0b",  # Amber
            name="Residuals",
            hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
        )
    )

    # Add normal distribution overlay
    x_range = np.linspace(residuals.min(), residuals.max(), 100)
    normal_curve = stats.norm.pdf(x_range, residuals.mean(), residuals.std())
    # Scale to match histogram
    normal_curve_scaled = normal_curve * len(residuals) * (residuals.max() - residuals.min()) / 30

    fig.add_trace(
        go.Scatter(
            x=x_range,
            y=normal_curve_scaled,
            mode="lines",
            line=dict(color="#ef4444", width=2),  # Red
            name="Normal Distribution",
        )
    )

    layout_config = {
        "title": title or "Histogram of Residuals",
        "xaxis_title": "Residuals",
        "yaxis_title": "Frequency",
        "height": height,
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    # Apply theme
    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_acf(
    residuals: Union[np.ndarray, "pd.Series"],
    max_lags: int = 20,
    title: str = "Autocorrelation Function (ACF)",
    alpha: float = 0.05,
    theme: str = "emerald_dark",
    height: int = 500,
    width: Optional[int] = None,
) -> go.Figure:
    """Plot autocorrelation function of residuals.

    Displays the ACF as a bar chart with ±1.96/√n white-noise confidence
    bands (dashed lines) and individual lag confidence intervals from
    statsmodels as error bars.

    Parameters
    ----------
    residuals : array-like or pd.Series
        Residual values to analyse.
    max_lags : int, default 20
        Maximum number of lags to display (lag 0 is always included).
    title : str
        Plot title.
    alpha : float, default 0.05
        Significance level for the white-noise confidence bands
        (e.g. 0.05 gives ±1.96/√n).
    theme : str, default "emerald_dark"
        Visual theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark').
    height : int, default 500
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.  If None the Plotly default is used.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with ACF bars and confidence bands.

    Examples
    --------
    >>> import numpy as np
    >>> from py_visualize import plot_acf
    >>> residuals = np.random.randn(200)
    >>> fig = plot_acf(residuals, max_lags=30)
    >>> fig.show()
    """
    from statsmodels.tsa.stattools import acf as sm_acf

    residuals_arr = _coerce_to_array(residuals)
    n = len(residuals_arr)

    # statsmodels returns (acf_vals, confint) when alpha is set
    acf_vals, confint = sm_acf(residuals_arr, nlags=max_lags, alpha=alpha)

    lags = np.arange(len(acf_vals))  # 0, 1, ..., max_lags

    # White-noise confidence band: ±z_{α/2} / √n
    import scipy.stats as _stats

    z = _stats.norm.ppf(1 - alpha / 2)
    wn_bound = z / np.sqrt(n)

    # Error bars: deviation from the ACF value itself (confint columns are absolute)
    err_lower = acf_vals - confint[:, 0]
    err_upper = confint[:, 1] - acf_vals

    fig = go.Figure()

    # Bars
    fig.add_trace(
        go.Bar(
            x=lags,
            y=acf_vals,
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_upper,
                arrayminus=err_lower,
                color="#94a3b8",  # Slate-400 — subtle error bars
                thickness=1.5,
                width=4,
            ),
            marker_color="#10b981",  # Emerald-500 — matches primary theme colour
            name="ACF",
            hovertemplate="Lag %{x}<br>ACF: %{y:.4f}<extra></extra>",
        )
    )

    # Upper confidence band (+wn_bound)
    fig.add_hline(
        y=wn_bound,
        line_dash="dash",
        line_color="#ef4444",  # Red
        line_width=1.5,
        annotation_text=f"+{z:.2f}/\u221an",
        annotation_position="top right",
    )

    # Lower confidence band (-wn_bound)
    fig.add_hline(
        y=-wn_bound,
        line_dash="dash",
        line_color="#ef4444",
        line_width=1.5,
        annotation_text=f"-{z:.2f}/\u221an",
        annotation_position="bottom right",
    )

    # Zero reference line
    fig.add_hline(y=0, line_color="#64748b", line_width=1)

    layout_config_acf: dict = {
        "title": title,
        "xaxis_title": "Lag",
        "yaxis_title": "Autocorrelation",
        "height": height,
        "showlegend": False,
        "bargap": 0.3,
    }

    if width is not None:
        layout_config_acf["width"] = width

    fig.update_layout(**layout_config_acf)

    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_pacf(
    residuals: Union[np.ndarray, "pd.Series"],
    max_lags: int = 20,
    title: str = "Partial Autocorrelation Function (PACF)",
    alpha: float = 0.05,
    theme: str = "emerald_dark",
    height: int = 500,
    width: Optional[int] = None,
) -> go.Figure:
    """Plot partial autocorrelation function of residuals.

    Displays the PACF as a bar chart with ±1.96/√n white-noise confidence
    bands (dashed lines) and individual lag confidence intervals from
    statsmodels as error bars.

    Parameters
    ----------
    residuals : array-like or pd.Series
        Residual values to analyse.
    max_lags : int, default 20
        Maximum number of lags to display.
    title : str
        Plot title.
    alpha : float, default 0.05
        Significance level for the white-noise confidence bands.
    theme : str, default "emerald_dark"
        Visual theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark').
    height : int, default 500
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.  If None the Plotly default is used.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with PACF bars and confidence bands.

    Examples
    --------
    >>> import numpy as np
    >>> from py_visualize import plot_pacf
    >>> residuals = np.random.randn(200)
    >>> fig = plot_pacf(residuals, max_lags=30)
    >>> fig.show()
    """
    from statsmodels.tsa.stattools import pacf as sm_pacf

    residuals_arr = _coerce_to_array(residuals)
    n = len(residuals_arr)

    # statsmodels refuses nlags >= n/2. A short series still gets a plot.
    limit = n // 2 - 1
    if max_lags > limit:
        warnings.warn(
            f"max_lags={max_lags} does not fit {n} observations "
            f"(partial correlations stop at {limit}). Showing {limit}.",
            UserWarning,
            stacklevel=2,
        )
        max_lags = limit

    # statsmodels returns (pacf_vals, confint) when alpha is set
    pacf_vals, confint = sm_pacf(residuals_arr, nlags=max_lags, alpha=alpha)

    lags = np.arange(len(pacf_vals))  # 0, 1, ..., max_lags

    import scipy.stats as _stats

    z = _stats.norm.ppf(1 - alpha / 2)
    wn_bound = z / np.sqrt(n)

    err_lower = pacf_vals - confint[:, 0]
    err_upper = confint[:, 1] - pacf_vals

    fig = go.Figure()

    # Bars — amber to distinguish visually from ACF
    fig.add_trace(
        go.Bar(
            x=lags,
            y=pacf_vals,
            error_y=dict(
                type="data",
                symmetric=False,
                array=err_upper,
                arrayminus=err_lower,
                color="#94a3b8",
                thickness=1.5,
                width=4,
            ),
            marker_color="#f59e0b",  # Amber-500
            name="PACF",
            hovertemplate="Lag %{x}<br>PACF: %{y:.4f}<extra></extra>",
        )
    )

    # Upper confidence band
    fig.add_hline(
        y=wn_bound,
        line_dash="dash",
        line_color="#ef4444",
        line_width=1.5,
        annotation_text=f"+{z:.2f}/\u221an",
        annotation_position="top right",
    )

    # Lower confidence band
    fig.add_hline(
        y=-wn_bound,
        line_dash="dash",
        line_color="#ef4444",
        line_width=1.5,
        annotation_text=f"-{z:.2f}/\u221an",
        annotation_position="bottom right",
    )

    # Zero reference line
    fig.add_hline(y=0, line_color="#64748b", line_width=1)

    layout_config_pacf: dict = {
        "title": title,
        "xaxis_title": "Lag",
        "yaxis_title": "Partial Autocorrelation",
        "height": height,
        "showlegend": False,
        "bargap": 0.3,
    }

    if width is not None:
        layout_config_pacf["width"] = width

    fig.update_layout(**layout_config_pacf)

    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def _coerce_to_array(x: Union[np.ndarray, "pd.Series"]) -> np.ndarray:
    """Convert array-like input to a 1-D float64 numpy array.

    Parameters
    ----------
    x : array-like or pd.Series
        Input data.

    Returns
    -------
    np.ndarray
        1-D float64 array with NaN values dropped.

    Raises
    ------
    ValueError
        If the result has fewer than 4 observations (statsmodels minimum).
    """
    if isinstance(x, pd.Series):
        arr = x.dropna().to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(x, dtype=np.float64).ravel()
        arr = arr[~np.isnan(arr)]

    if arr.ndim != 1:
        raise ValueError("residuals must be a 1-D array or Series.")

    if len(arr) < 4:
        raise ValueError(f"At least 4 observations are required; got {len(arr)}.")

    return arr


def plot_quantile_scatter(
    data,
    x_col: str,
    y_col: str,
    n_quantiles: int = 4,
    group_col: str | None = None,
    theme: str = "emerald_dark",
    title: str | None = None,
) -> go.Figure:
    """
    Scatter plot stratified by response-quantile group.

    Colours points by which quantile of y_col they fall in, making it easy
    to see if the x-y relationship changes at the tails of the distribution.

    Args:
        data: DataFrame or ModelFit/WorkflowFit (extracts outputs if so).
        x_col: Column for x-axis.
        y_col: Column for y-axis (also used to compute quantile groups).
        n_quantiles: Number of quantile groups (default 4 = quartiles).
        group_col: Optional column. Each observed value gets its own panel.
            Quantiles are cut on the rows that remain. Rows with a missing
            group value are left out.
        theme: Visualisation theme name.
        title: Plot title (auto-generated if None).

    Returns:
        plotly.graph_objects.Figure
    """
    # Accept ModelFit/WorkflowFit by extracting outputs
    if hasattr(data, "extract_outputs"):
        outputs, _, _ = data.extract_outputs()
        df = outputs
    elif hasattr(data, "outputs"):
        df = data.outputs
    else:
        df = data

    df = df.copy()
    if x_col not in df.columns:
        raise ValueError(f"x_col '{x_col}' not found in data. Available: {list(df.columns)}")
    if y_col not in df.columns:
        raise ValueError(f"y_col '{y_col}' not found in data. Available: {list(df.columns)}")
    if group_col is not None:
        if group_col not in df.columns:
            raise ValueError(
                f"group_col '{group_col}' not found in data. Available: {list(df.columns)}"
            )
        df = df.dropna(subset=[group_col])
        if df.empty:
            raise ValueError(f"group_col '{group_col}' has no values")

    # Assign quantile labels on the rows that will be drawn.
    labels = [
        f"Q{i + 1} ({int(i / n_quantiles * 100)}-{int((i + 1) / n_quantiles * 100)}%)"
        for i in range(n_quantiles)
    ]
    df["_quantile_group"] = pd.qcut(df[y_col], q=n_quantiles, labels=labels, duplicates="drop")

    # Colour palette — evenly spaced from blue to red
    palette = (
        [f"hsl({int(240 - i * 240 / (n_quantiles - 1))}, 70%, 55%)" for i in range(n_quantiles)]
        if n_quantiles > 1
        else ["hsl(120, 70%, 55%)"]
    )
    categories = list(df["_quantile_group"].cat.categories)

    def _traces(part: pd.DataFrame, show_legend: bool) -> list:
        traces = []
        for i, label in enumerate(categories):
            subset = part[part["_quantile_group"] == label]
            if subset.empty:
                continue
            traces.append(
                go.Scatter(
                    x=subset[x_col],
                    y=subset[y_col],
                    mode="markers",
                    name=str(label),
                    showlegend=show_legend,
                    marker=dict(color=palette[i], size=6, opacity=0.7),
                )
            )
        return traces

    plot_title = title or f"{x_col} vs {y_col} by {n_quantiles}-Quantile Group"
    if group_col is None:
        fig = go.Figure(data=_traces(df, True))
        fig.update_layout(
            title=plot_title,
            xaxis_title=x_col,
            yaxis_title=y_col,
            legend_title=f"{y_col} quantile",
        )
    else:
        groups = list(dict.fromkeys(df[group_col].tolist()))
        fig = make_subplots(
            rows=1,
            cols=len(groups),
            subplot_titles=[str(group) for group in groups],
            shared_yaxes=True,
        )
        for col_i, group_value in enumerate(groups, start=1):
            for trace in _traces(df[df[group_col] == group_value], col_i == 1):
                fig.add_trace(trace, row=1, col=col_i)
        fig.update_layout(title=plot_title, legend_title=f"{y_col} quantile")
        fig.update_xaxes(title_text=x_col)
        fig.update_yaxes(title_text=y_col, row=1, col=1)

    try:
        from py_visualize.themes import apply_theme

        fig = apply_theme(fig, theme)
    except Exception:
        pass

    return fig
