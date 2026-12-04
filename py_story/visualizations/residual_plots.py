"""
Residual diagnostics visualizations.

Provides residual plots for model validation including:
- Residuals vs Fitted
- Q-Q plots for normality
- Residual histogram
- Residuals vs each predictor
- Scale-Location plot
- Diagnostics summary panel
"""

from typing import Optional, List, Dict, Union, TYPE_CHECKING
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_residuals_vs_fitted(
    outputs_df: pd.DataFrame,
    title: str = "Residuals vs Fitted Values",
    height: int = 400,
    width: int = 600,
    show_loess: bool = True,
    highlight_outliers: bool = True,
    outlier_threshold: float = 2.0,
) -> "go.Figure":
    """
    Create residuals vs fitted values scatter plot.

    Used to detect non-linearity, heteroscedasticity, and outliers.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame from extract_outputs()[0]
        Required columns: fitted, residuals
    title : str
        Plot title
    height : int
        Plot height in pixels
    width : int
        Plot width in pixels
    show_loess : bool
        Whether to show LOESS smoother line
    highlight_outliers : bool
        Whether to highlight outlier points
    outlier_threshold : float
        Standardized residual threshold for outliers

    Returns
    -------
    plotly.graph_objects.Figure
        Residuals vs fitted scatter plot
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    df = outputs_df.copy()

    # Filter to rows with both fitted and residuals
    df = df.dropna(subset=["fitted", "residuals"])

    if len(df) == 0:
        raise ValueError("No valid fitted/residuals data")

    # Standardize residuals for outlier detection
    residual_std = df["residuals"].std()
    if residual_std > 0:
        df["std_residuals"] = df["residuals"] / residual_std
    else:
        df["std_residuals"] = 0

    # Identify outliers
    df["is_outlier"] = df["std_residuals"].abs() > outlier_threshold

    fig = go.Figure()

    # Add reference line at 0
    x_range = [df["fitted"].min(), df["fitted"].max()]
    fig.add_shape(
        type="line",
        x0=x_range[0],
        x1=x_range[1],
        y0=0,
        y1=0,
        line=dict(color="#BDC3C7", width=2, dash="dash"),
        layer="below",
    )

    # Add non-outlier points
    non_outliers = df[~df["is_outlier"]]
    if len(non_outliers) > 0:
        fig.add_trace(
            go.Scatter(
                x=non_outliers["fitted"],
                y=non_outliers["residuals"],
                mode="markers",
                marker=dict(size=6, color="#3498DB", opacity=0.6),
                name="Residuals",
                hovertemplate=("Fitted: %{x:.3f}<br>" "Residual: %{y:.3f}" "<extra></extra>"),
            )
        )

    # Highlight outliers
    if highlight_outliers:
        outliers = df[df["is_outlier"]]
        if len(outliers) > 0:
            fig.add_trace(
                go.Scatter(
                    x=outliers["fitted"],
                    y=outliers["residuals"],
                    mode="markers",
                    marker=dict(size=10, color="#E74C3C", symbol="diamond"),
                    name=f"Outliers (|z| > {outlier_threshold})",
                    hovertemplate=(
                        "<b>OUTLIER</b><br>"
                        "Fitted: %{x:.3f}<br>"
                        "Residual: %{y:.3f}<br>"
                        "Std Residual: %{customdata:.2f}"
                        "<extra></extra>"
                    ),
                    customdata=outliers["std_residuals"],
                )
            )

    # Add LOESS smoother
    if show_loess and len(df) > 10:
        try:
            from scipy.ndimage import uniform_filter1d

            # Sort by fitted values and compute moving average
            sorted_df = df.sort_values("fitted")
            window = max(int(len(df) * 0.1), 5)
            smoothed = uniform_filter1d(sorted_df["residuals"].values, size=window, mode="nearest")

            fig.add_trace(
                go.Scatter(
                    x=sorted_df["fitted"],
                    y=smoothed,
                    mode="lines",
                    line=dict(color="#E74C3C", width=2),
                    name="Smoother",
                    hoverinfo="skip",
                )
            )
        except ImportError:
            pass

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title="Fitted Values",
            title_font=dict(size=14, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title="Residuals",
            title_font=dict(size=14, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def plot_qq(
    outputs_df: pd.DataFrame,
    title: str = "Q-Q Plot (Normality Check)",
    height: int = 400,
    width: int = 400,
) -> "go.Figure":
    """
    Create Q-Q plot for residual normality assessment.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame with 'residuals' column
    title : str
        Plot title
    height : int
        Plot height
    width : int
        Plot width

    Returns
    -------
    plotly.graph_objects.Figure
        Q-Q plot
    """
    try:
        import plotly.graph_objects as go
        from scipy import stats
    except ImportError:
        raise ImportError("Plotly and scipy required")

    residuals = outputs_df["residuals"].dropna().values

    if len(residuals) < 3:
        raise ValueError("Need at least 3 residuals for Q-Q plot")

    # Compute theoretical quantiles
    # probplot returns ((theoretical_quantiles, sample_quantiles), (slope, intercept, r))
    (theoretical_quantiles, sample_quantiles), _ = stats.probplot(residuals, dist="norm")

    fig = go.Figure()

    # Add reference line (y = x after standardization)
    line_min = min(theoretical_quantiles.min(), sample_quantiles.min())
    line_max = max(theoretical_quantiles.max(), sample_quantiles.max())

    fig.add_shape(
        type="line",
        x0=line_min,
        x1=line_max,
        y0=line_min,
        y1=line_max,
        line=dict(color="#E74C3C", width=2, dash="dash"),
        layer="below",
    )

    # Add Q-Q points
    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=sample_quantiles,
            mode="markers",
            marker=dict(size=6, color="#3498DB", opacity=0.7),
            name="Sample vs Theoretical",
            hovertemplate=("Theoretical: %{x:.3f}<br>" "Sample: %{y:.3f}" "<extra></extra>"),
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title="Theoretical Quantiles",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title="Sample Quantiles",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )

    return fig


def plot_residual_histogram(
    outputs_df: pd.DataFrame,
    title: str = "Residual Distribution",
    height: int = 400,
    width: int = 500,
    show_normal: bool = True,
    bins: int = 30,
) -> "go.Figure":
    """
    Create histogram of residuals with normal curve overlay.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame with 'residuals' column
    title : str
        Plot title
    height : int
        Plot height
    width : int
        Plot width
    show_normal : bool
        Whether to overlay normal distribution curve
    bins : int
        Number of histogram bins

    Returns
    -------
    plotly.graph_objects.Figure
        Residual histogram
    """
    try:
        import plotly.graph_objects as go
        from scipy import stats
    except ImportError:
        raise ImportError("Plotly and scipy required")

    residuals = outputs_df["residuals"].dropna().values

    fig = go.Figure()

    # Add histogram
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=bins,
            name="Residuals",
            marker=dict(color="#3498DB", line=dict(color="white", width=1)),
            opacity=0.7,
            histnorm="probability density",
        )
    )

    # Add normal curve
    if show_normal:
        mu = np.mean(residuals)
        sigma = np.std(residuals)

        x_range = np.linspace(residuals.min(), residuals.max(), 100)
        y_normal = stats.norm.pdf(x_range, mu, sigma)

        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_normal,
                mode="lines",
                line=dict(color="#E74C3C", width=3),
                name="Normal Distribution",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title="Residual Value",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title="Density", title_font=dict(size=12, color="#34495E"), gridcolor="rgba(0,0,0,0.1)"
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        barmode="overlay",
    )

    return fig


def plot_scale_location(
    outputs_df: pd.DataFrame,
    title: str = "Scale-Location Plot",
    height: int = 400,
    width: int = 600,
) -> "go.Figure":
    """
    Create scale-location plot for heteroscedasticity detection.

    Shows sqrt(|standardized residuals|) vs fitted values.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame with fitted and residuals
    title : str
        Plot title
    height : int
        Plot height
    width : int
        Plot width

    Returns
    -------
    plotly.graph_objects.Figure
        Scale-location plot
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    df = outputs_df.dropna(subset=["fitted", "residuals"]).copy()

    # Standardize residuals
    residual_std = df["residuals"].std()
    if residual_std > 0:
        df["std_residuals"] = df["residuals"] / residual_std
    else:
        df["std_residuals"] = 0

    # Compute sqrt(|standardized residuals|)
    df["sqrt_abs_std_resid"] = np.sqrt(np.abs(df["std_residuals"]))

    fig = go.Figure()

    # Add scatter
    fig.add_trace(
        go.Scatter(
            x=df["fitted"],
            y=df["sqrt_abs_std_resid"],
            mode="markers",
            marker=dict(size=6, color="#3498DB", opacity=0.6),
            name="Scale-Location",
            hovertemplate=("Fitted: %{x:.3f}<br>" "sqrt(|Std Resid|): %{y:.3f}" "<extra></extra>"),
        )
    )

    # Add smoother
    if len(df) > 10:
        try:
            from scipy.ndimage import uniform_filter1d

            sorted_df = df.sort_values("fitted")
            window = max(int(len(df) * 0.1), 5)
            smoothed = uniform_filter1d(
                sorted_df["sqrt_abs_std_resid"].values, size=window, mode="nearest"
            )

            fig.add_trace(
                go.Scatter(
                    x=sorted_df["fitted"],
                    y=smoothed,
                    mode="lines",
                    line=dict(color="#E74C3C", width=2),
                    name="Smoother",
                    hoverinfo="skip",
                )
            )
        except ImportError:
            pass

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title="Fitted Values",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title="sqrt(|Standardized Residuals|)",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )

    return fig


def plot_residual_diagnostics_panel(
    outputs_df: pd.DataFrame,
    diagnostics_dict: Optional[Dict] = None,
    title: str = "Residual Diagnostics",
    height: int = 800,
    width: int = 1200,
) -> "go.Figure":
    """
    Create comprehensive 2x2 residual diagnostics panel.

    Layout:
    - Top-left: Residuals vs Fitted
    - Top-right: Q-Q Plot
    - Bottom-left: Residual Histogram
    - Bottom-right: Diagnostics Summary Table

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame from extract_outputs()[0]
    diagnostics_dict : dict, optional
        Dictionary of diagnostic test results:
        - shapiro_stat, shapiro_p: Shapiro-Wilk test
        - bp_stat, bp_p: Breusch-Pagan test
        - dw_stat: Durbin-Watson statistic
    title : str
        Panel title
    height : int
        Panel height
    width : int
        Panel width

    Returns
    -------
    plotly.graph_objects.Figure
        Comprehensive diagnostics panel

    Examples
    --------
    >>> outputs, _, _ = fit.extract_outputs()
    >>> diagnostics = compute_diagnostics(outputs)
    >>> fig = plot_residual_diagnostics_panel(outputs, diagnostics)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        from scipy import stats
    except ImportError:
        raise ImportError("Plotly and scipy required")

    df = outputs_df.dropna(subset=["fitted", "residuals"]).copy()
    residuals = df["residuals"].values

    # Create 2x2 subplots
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Residuals vs Fitted",
            "Q-Q Plot (Normality)",
            "Residual Distribution",
            "Diagnostic Tests",
        ),
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "table"}],
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
    )

    # ========== TOP-LEFT: Residuals vs Fitted ==========
    # Reference line
    x_range = [df["fitted"].min(), df["fitted"].max()]
    fig.add_shape(
        type="line",
        x0=x_range[0],
        x1=x_range[1],
        y0=0,
        y1=0,
        line=dict(color="#BDC3C7", width=2, dash="dash"),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df["fitted"],
            y=df["residuals"],
            mode="markers",
            marker=dict(size=5, color="#3498DB", opacity=0.6),
            showlegend=False,
            hovertemplate="Fitted: %{x:.3f}<br>Residual: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ========== TOP-RIGHT: Q-Q Plot ==========
    (theoretical, sample), _ = stats.probplot(residuals, dist="norm")

    # Reference line
    line_min = min(theoretical.min(), sample.min())
    line_max = max(theoretical.max(), sample.max())
    fig.add_shape(
        type="line",
        x0=line_min,
        x1=line_max,
        y0=line_min,
        y1=line_max,
        line=dict(color="#E74C3C", width=2, dash="dash"),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=theoretical,
            y=sample,
            mode="markers",
            marker=dict(size=5, color="#3498DB", opacity=0.7),
            showlegend=False,
            hovertemplate="Theoretical: %{x:.3f}<br>Sample: %{y:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # ========== BOTTOM-LEFT: Histogram ==========
    mu = np.mean(residuals)
    sigma = np.std(residuals)
    x_range_hist = np.linspace(residuals.min(), residuals.max(), 100)
    y_normal = stats.norm.pdf(x_range_hist, mu, sigma)

    # Scale normal curve to match histogram
    hist_heights, hist_bins = np.histogram(residuals, bins=30, density=True)

    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            marker=dict(color="#3498DB", line=dict(color="white", width=1)),
            opacity=0.7,
            histnorm="probability density",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_range_hist,
            y=y_normal,
            mode="lines",
            line=dict(color="#E74C3C", width=3),
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # ========== BOTTOM-RIGHT: Diagnostics Table ==========
    # Compute diagnostics if not provided
    if diagnostics_dict is None:
        diagnostics_dict = {}

        # Shapiro-Wilk test (for normality)
        if len(residuals) >= 3 and len(residuals) <= 5000:
            stat, p = stats.shapiro(residuals[:5000])  # Limit for performance
            diagnostics_dict["shapiro_stat"] = stat
            diagnostics_dict["shapiro_p"] = p

        # Durbin-Watson (autocorrelation)
        if len(residuals) > 1:
            diff = np.diff(residuals)
            dw = np.sum(diff**2) / np.sum(residuals**2)
            diagnostics_dict["dw_stat"] = dw

        # Basic stats
        diagnostics_dict["mean"] = np.mean(residuals)
        diagnostics_dict["std"] = np.std(residuals)
        diagnostics_dict["skewness"] = stats.skew(residuals)
        diagnostics_dict["kurtosis"] = stats.kurtosis(residuals)

    # Build table data
    test_names = []
    test_values = []
    test_status = []

    # Shapiro-Wilk
    if "shapiro_p" in diagnostics_dict:
        test_names.append("Shapiro-Wilk (Normality)")
        p = diagnostics_dict["shapiro_p"]
        test_values.append(f"p = {p:.4f}")
        test_status.append("OK" if p > 0.05 else "FAIL")

    # Durbin-Watson
    if "dw_stat" in diagnostics_dict:
        test_names.append("Durbin-Watson (Autocorr)")
        dw = diagnostics_dict["dw_stat"]
        test_values.append(f"DW = {dw:.3f}")
        test_status.append("OK" if 1.5 < dw < 2.5 else "CHECK")

    # Skewness
    if "skewness" in diagnostics_dict:
        test_names.append("Skewness")
        skew = diagnostics_dict["skewness"]
        test_values.append(f"{skew:.3f}")
        test_status.append("OK" if abs(skew) < 1 else "CHECK")

    # Kurtosis
    if "kurtosis" in diagnostics_dict:
        test_names.append("Excess Kurtosis")
        kurt = diagnostics_dict["kurtosis"]
        test_values.append(f"{kurt:.3f}")
        test_status.append("OK" if abs(kurt) < 3 else "CHECK")

    # Mean (should be near 0)
    if "mean" in diagnostics_dict:
        test_names.append("Mean Residual")
        mean = diagnostics_dict["mean"]
        test_values.append(f"{mean:.4f}")
        test_status.append("OK" if abs(mean) < 0.01 * diagnostics_dict.get("std", 1) else "CHECK")

    # Color-code status
    status_colors = []
    for s in test_status:
        if s == "OK":
            status_colors.append("#27AE60")
        elif s == "FAIL":
            status_colors.append("#E74C3C")
        else:
            status_colors.append("#F39C12")

    # Create table
    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Test</b>", "<b>Value</b>", "<b>Status</b>"],
                fill_color="#34495E",
                font=dict(color="white", size=12),
                align="left",
            ),
            cells=dict(
                values=[test_names, test_values, test_status],
                fill_color=[
                    ["white"] * len(test_names),
                    ["white"] * len(test_names),
                    [[c] for c in status_colors],
                ],
                font=dict(size=11),
                align="left",
                height=28,
            ),
        ),
        row=2,
        col=2,
    )

    # Update axes
    fig.update_xaxes(title_text="Fitted", row=1, col=1, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(title_text="Residuals", row=1, col=1, gridcolor="rgba(0,0,0,0.1)")
    fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(title_text="Sample Quantiles", row=1, col=2, gridcolor="rgba(0,0,0,0.1)")
    fig.update_xaxes(title_text="Residual", row=2, col=1, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(title_text="Density", row=2, col=1, gridcolor="rgba(0,0,0,0.1)")

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="#2C3E50"), x=0.5, xanchor="center"),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        showlegend=False,
    )

    return fig


def plot_residuals_vs_predictor(
    outputs_df: pd.DataFrame,
    data: pd.DataFrame,
    predictor: str,
    title: Optional[str] = None,
    height: int = 400,
    width: int = 500,
) -> "go.Figure":
    """
    Plot residuals against a specific predictor variable.

    Useful for detecting non-linear relationships that weren't captured.

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs DataFrame with 'residuals' column
    data : pd.DataFrame
        Original data with predictor column
    predictor : str
        Name of predictor variable to plot against
    title : str, optional
        Plot title (auto-generated if None)
    height : int
        Plot height
    width : int
        Plot width

    Returns
    -------
    plotly.graph_objects.Figure
        Residuals vs predictor scatter plot
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    if title is None:
        title = f"Residuals vs {predictor}"

    # Align data - assume same index
    if len(outputs_df) != len(data):
        raise ValueError("outputs_df and data must have same length")

    residuals = outputs_df["residuals"].values
    predictor_vals = data[predictor].values

    # Remove NaN
    mask = ~(np.isnan(residuals) | pd.isna(predictor_vals))
    residuals = residuals[mask]
    predictor_vals = np.array(predictor_vals)[mask]

    fig = go.Figure()

    # Reference line
    fig.add_shape(
        type="line",
        x0=np.nanmin(predictor_vals),
        x1=np.nanmax(predictor_vals),
        y0=0,
        y1=0,
        line=dict(color="#BDC3C7", width=2, dash="dash"),
    )

    # Scatter
    fig.add_trace(
        go.Scatter(
            x=predictor_vals,
            y=residuals,
            mode="markers",
            marker=dict(size=6, color="#3498DB", opacity=0.6),
            hovertemplate=f"{predictor}: %{{x:.3f}}<br>Residual: %{{y:.3f}}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title=predictor, title_font=dict(size=12, color="#34495E"), gridcolor="rgba(0,0,0,0.1)"
        ),
        yaxis=dict(
            title="Residuals",
            title_font=dict(size=12, color="#34495E"),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )

    return fig
