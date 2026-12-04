"""
Advanced visualization functions for divergence analysis.

Provides additional plots for comprehensive analysis:
- Divergence vs return scatter plots
- Rolling relationship metrics
- Panel summary dashboards
- Vintage audit visualizations
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.visualization.config import PlotFigure, check_backend, get_config

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


def plot_horizon_comparison(
    panel: DivergencePanel,
    *,
    metrics: list[str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Compare convergence metrics across entry horizons.

    Creates a multi-panel bar chart showing convergence metrics for each
    horizon, enabling quick visual comparison of signal behaviour at
    different distances from settlement.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to analyze. Must contain sufficient complete
        cohorts for convergence analysis.
    metrics : list[str], optional
        Metrics to plot. Each metric becomes one subplot.
        Default: ``['compression_rate', 'directional_consistency', 'n_cohorts']``.
        Valid values are any column produced by
        ``ConvergenceAnalysis.compare_horizons()``:
        ``compression_rate``, ``directional_consistency``, ``n_cohorts``,
        ``mean_divergence``, ``std_divergence``.
    title : str, optional
        Overall figure title.
        Default: ``"Convergence Metrics by Entry Horizon"``.
    figsize : tuple[float, float], optional
        Figure size in inches (width, height).
    backend : str, optional
        ``'matplotlib'`` or ``'plotly'``.

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure.

    Raises
    ------
    InsufficientDataError
        If there are no complete cohorts available for analysis.

    Examples
    --------
    >>> from py_signals.visualization import plot_horizon_comparison
    >>> fig = plot_horizon_comparison(panel)
    >>> fig = plot_horizon_comparison(
    ...     panel,
    ...     metrics=["compression_rate", "mean_divergence"],
    ...     backend="plotly",
    ... )
    """
    from py_signals.analysis.convergence import analyze_convergence

    config = get_config()
    backend = backend or config.default_backend
    check_backend(backend)

    if metrics is None:
        metrics = ["compression_rate", "directional_consistency", "n_cohorts"]

    if title is None:
        title = "Convergence Metrics by Entry Horizon"

    # Build convergence analysis from panel
    cohorts = panel.as_cohorts()
    analysis = analyze_convergence(cohorts)
    comparison = analysis.compare_horizons()

    # Validate requested metrics exist
    valid_metrics = [m for m in metrics if m in comparison.columns]
    if not valid_metrics:
        raise ValueError(
            f"None of the requested metrics are available: {metrics}. "
            f"Available: {[c for c in comparison.columns if c != 'horizon']}"
        )

    if backend == "matplotlib":
        return _horizon_comparison_matplotlib(
            comparison, valid_metrics, title, figsize, config
        )
    else:
        return _horizon_comparison_plotly(
            comparison, valid_metrics, title, figsize, config
        )


def _horizon_comparison_matplotlib(
    comparison: pd.DataFrame,
    metrics: list[str],
    title: str,
    figsize: tuple[float, float] | None,
    config: Any,
) -> PlotFigure:
    """Create multi-panel horizon comparison bar chart with matplotlib."""
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import HORIZON_PALETTE

    n_metrics = len(metrics)

    if figsize is None:
        figsize = (config.default_figsize[0], 3.0 * n_metrics + 1.0)

    fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, sharex=True)
    if n_metrics == 1:
        axes = [axes]

    # Build horizon labels and colors
    horizons = comparison["horizon"].values
    x_labels = [f"M+{h}" for h in horizons]
    bar_colors = [HORIZON_PALETTE.get(int(h), "#95a5a6") for h in horizons]

    _metric_labels: dict[str, str] = {
        "compression_rate": "Compression Rate",
        "directional_consistency": "Directional Consistency",
        "n_cohorts": "Number of Cohorts",
        "mean_divergence": "Mean Divergence",
        "std_divergence": "Std Divergence",
    }

    x_positions = range(len(horizons))

    for ax, metric in zip(axes, metrics, strict=False):
        values = comparison[metric].values
        ax.bar(x_positions, values, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax.set_ylabel(_metric_labels.get(metric, metric.replace("_", " ").title()))
        ax.grid(True, axis="y", alpha=0.3)

        # Add value labels on bars
        for i, v in enumerate(values):
            if pd.notna(v):
                fmt = f"{v:.2f}" if isinstance(v, float) else str(v)
                ax.text(
                    i,
                    v,
                    fmt,
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    axes[-1].set_xticks(list(x_positions))
    axes[-1].set_xticklabels(x_labels)
    axes[-1].set_xlabel("Horizon")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def _horizon_comparison_plotly(
    comparison: pd.DataFrame,
    metrics: list[str],
    title: str,
    figsize: tuple[float, float] | None,
    config: Any,
) -> PlotFigure:
    """Create multi-panel horizon comparison bar chart with plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from py_signals.visualization.config import HORIZON_PALETTE

    n_metrics = len(metrics)

    if figsize is None:
        figsize = (config.default_figsize[0], 3.0 * n_metrics + 1.0)

    _metric_labels: dict[str, str] = {
        "compression_rate": "Compression Rate",
        "directional_consistency": "Directional Consistency",
        "n_cohorts": "Number of Cohorts",
        "mean_divergence": "Mean Divergence",
        "std_divergence": "Std Divergence",
    }

    fig = make_subplots(
        rows=n_metrics,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[
            _metric_labels.get(m, m.replace("_", " ").title()) for m in metrics
        ],
    )

    horizons = comparison["horizon"].values
    x_labels = [f"M+{h}" for h in horizons]
    bar_colors = [HORIZON_PALETTE.get(int(h), "#95a5a6") for h in horizons]

    for i, metric in enumerate(metrics, 1):
        values = comparison[metric].values
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=values,
                marker_color=bar_colors,
                text=[
                    f"{v:.2f}" if pd.notna(v) and isinstance(v, float) else str(v)
                    for v in values
                ],
                textposition="outside",
                showlegend=False,
                name=_metric_labels.get(metric, metric),
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(
            title_text=_metric_labels.get(metric, metric.replace("_", " ").title()),
            row=i,
            col=1,
        )

    fig.update_xaxes(title_text="Horizon", row=n_metrics, col=1)

    width, height = int(figsize[0] * 80), int(figsize[1] * 80)
    fig.update_layout(title=title, width=width, height=height)

    return fig


def plot_divergence_return_scatter(
    panel: DivergencePanel,
    *,
    return_horizon: int = 1,
    by_horizon: bool = False,
    horizons: list[int] | None = None,
    show_regression: bool = True,
    show_ci: bool = True,
    ci_level: float = 0.95,
    highlight_outliers: bool = True,
    outlier_threshold: float = 2.0,
    color_by: str = "horizon",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Scatter plot of entry divergence vs convergence return.

    X-axis: divergence at entry horizon (absolute value).
    Y-axis: convergence amount (abs(entry_div) - abs(exit_div)).

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    return_horizon : int, default 1
        Exit horizon for return calculation
    by_horizon : bool, default False
        Create faceted plots by entry horizon
    horizons : list[int], optional
        Entry horizons to include. Default: [2, 3, 4]
    show_regression : bool, default True
        Show OLS regression line
    show_ci : bool, default True
        Show confidence band around regression
    ci_level : float, default 0.95
        Confidence level for band
    highlight_outliers : bool, default True
        Highlight points beyond z-score threshold
    outlier_threshold : float, default 2.0
        Z-score threshold for outlier identification
    color_by : str, default "horizon"
        Color points by: "horizon", "direction", "target", or None
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    backend : str, optional
        Plotting backend

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure
    """
    config = get_config()
    backend = backend or config.default_backend
    check_backend(backend)

    if figsize is None:
        figsize = config.default_figsize

    if horizons is None:
        horizons = [2, 3, 4]

    if title is None:
        title = "Divergence vs Convergence Return"

    cohorts = panel.as_cohorts()
    scatter_data = []

    for cohort in cohorts.filter_complete():
        for h in horizons:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue

            exit_div = cohort.divergence_at_horizon(return_horizon)
            if exit_div is None:
                exit_div = 0.0

            ret = abs(entry_div) - abs(exit_div)

            scatter_data.append(
                {
                    "entry_divergence": entry_div,
                    "abs_entry_divergence": abs(entry_div),
                    "return": ret,
                    "horizon": h,
                    "direction": "long" if entry_div > 0 else "short",
                    "target": cohort.target_period,
                }
            )

    if not scatter_data:
        raise ValueError("No data available for scatter plot")

    df = pd.DataFrame(scatter_data)

    if len(df) > 2 and df["return"].std() > 0:
        z_scores = np.abs((df["return"] - df["return"].mean()) / df["return"].std())
        df["is_outlier"] = z_scores > outlier_threshold
    else:
        df["is_outlier"] = False

    if by_horizon:
        if backend == "matplotlib":
            return _scatter_faceted_matplotlib(
                df,
                horizons,
                color_by,
                show_regression,
                show_ci,
                ci_level,
                highlight_outliers,
                title,
                figsize,
            )
        else:
            return _scatter_faceted_plotly(
                df,
                horizons,
                color_by,
                show_regression,
                show_ci,
                ci_level,
                highlight_outliers,
                title,
                figsize,
            )

    if backend == "matplotlib":
        return _scatter_matplotlib(
            df,
            color_by,
            show_regression,
            show_ci,
            ci_level,
            highlight_outliers,
            title,
            figsize,
        )
    else:
        return _scatter_plotly(
            df,
            color_by,
            show_regression,
            show_ci,
            ci_level,
            highlight_outliers,
            title,
            figsize,
        )


def _compute_regression_ci(
    x: np.ndarray,
    y: np.ndarray,
    ci_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Compute OLS regression line and confidence band."""
    from scipy import stats

    slope, intercept, r_value, _p, std_err = stats.linregress(x, y)
    x_sorted = np.linspace(x.min(), x.max(), 100)
    y_pred = slope * x_sorted + intercept

    n = len(x)
    x_mean = x.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom == 0:
        denom = 1e-10
    se_line = std_err * np.sqrt(1.0 / n + (x_sorted - x_mean) ** 2 / denom)
    t_crit = stats.t.ppf((1 + ci_level) / 2, df=n - 2)
    ci_upper = y_pred + t_crit * se_line
    ci_lower = y_pred - t_crit * se_line

    return x_sorted, y_pred, ci_lower, ci_upper, slope, intercept, r_value


def _scatter_matplotlib(
    df: pd.DataFrame,
    color_by: str,
    show_regression: bool,
    show_ci: bool,
    ci_level: float,
    highlight_outliers: bool,
    title: str,
    figsize: tuple[float, float],
) -> PlotFigure:
    """Create scatter plot with matplotlib."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    normal = df[~df["is_outlier"]]
    outliers = df[df["is_outlier"]]

    color_map_horizon = {
        2: "#1f77b4",
        3: "#ff7f0e",
        4: "#2ca02c",
        5: "#d62728",
        6: "#9467bd",
    }

    if color_by == "horizon":
        for h in sorted(normal["horizon"].unique()):
            mask = normal["horizon"] == h
            ax.scatter(
                normal.loc[mask, "abs_entry_divergence"],
                normal.loc[mask, "return"],
                alpha=0.6,
                label=f"M+{h}",
                s=50,
                color=color_map_horizon.get(h, "#333333"),
            )
    elif color_by == "direction":
        for direction, color in [("long", "#2ca02c"), ("short", "#d62728")]:
            sub = normal[normal["direction"] == direction]
            if len(sub) > 0:
                ax.scatter(
                    sub["abs_entry_divergence"],
                    sub["return"],
                    color=color,
                    alpha=0.6,
                    s=50,
                    label=direction,
                )
    else:
        ax.scatter(normal["abs_entry_divergence"], normal["return"], alpha=0.6, s=50)

    if highlight_outliers and len(outliers) > 0:
        ax.scatter(
            outliers["abs_entry_divergence"],
            outliers["return"],
            color="#d62728",
            marker="x",
            s=100,
            linewidths=2,
            label=f"Outliers ({len(outliers)})",
            zorder=5,
        )

    if show_regression and len(df) > 2:
        x_arr = df["abs_entry_divergence"].values
        y_arr = df["return"].values
        x_line, y_line, ci_lower, ci_upper, _slope, _intercept, r_value = (
            _compute_regression_ci(x_arr, y_arr, ci_level)
        )
        ax.plot(
            x_line,
            y_line,
            "r--",
            linewidth=2,
            label=f"OLS (R\u00b2={r_value**2:.3f})",
        )
        if show_ci:
            ax.fill_between(
                x_line,
                ci_lower,
                ci_upper,
                alpha=0.15,
                color="red",
                label=f"{int(ci_level * 100)}% CI",
            )

    ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Entry Divergence (absolute)")
    ax.set_ylabel("Convergence Return")
    ax.set_title(title)
    ax.legend()

    plt.tight_layout()
    return fig


def _scatter_faceted_matplotlib(
    df: pd.DataFrame,
    horizons: list[int],
    color_by: str,
    show_regression: bool,
    show_ci: bool,
    ci_level: float,
    highlight_outliers: bool,
    title: str,
    figsize: tuple[float, float],
) -> PlotFigure:
    """Create faceted scatter plots by horizon with matplotlib."""
    import matplotlib.pyplot as plt

    n = len(horizons)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(figsize[0], figsize[1] * nrows / 2 + 1)
    )

    if n == 1:
        axes_flat = [axes]
    elif nrows == 1:
        axes_flat = list(axes)
    else:
        axes_flat = [ax for row in axes for ax in row]

    for ax, h in zip(axes_flat, horizons, strict=False):
        sub = df[df["horizon"] == h]
        if len(sub) == 0:
            ax.set_title(f"M+{h} (no data)")
            continue

        normal = sub[~sub["is_outlier"]]
        outliers_sub = sub[sub["is_outlier"]]

        ax.scatter(normal["abs_entry_divergence"], normal["return"], alpha=0.6, s=40)
        if highlight_outliers and len(outliers_sub) > 0:
            ax.scatter(
                outliers_sub["abs_entry_divergence"],
                outliers_sub["return"],
                color="#d62728",
                marker="x",
                s=80,
                linewidths=2,
            )

        if show_regression and len(sub) > 2:
            x_arr = sub["abs_entry_divergence"].values
            y_arr = sub["return"].values
            x_line, y_line, ci_lower, ci_upper, _s, _i, r_value = (
                _compute_regression_ci(x_arr, y_arr, ci_level)
            )
            ax.plot(
                x_line, y_line, "r--", linewidth=1.5, label=f"R\u00b2={r_value**2:.3f}"
            )
            if show_ci:
                ax.fill_between(x_line, ci_lower, ci_upper, alpha=0.15, color="red")
            ax.legend(fontsize=8)

        ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
        ax.set_title(f"M+{h}")
        ax.set_xlabel("Entry Divergence (abs)")
        ax.set_ylabel("Return")

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def _scatter_plotly(
    df: pd.DataFrame,
    color_by: str,
    show_regression: bool,
    show_ci: bool,
    ci_level: float,
    highlight_outliers: bool,
    title: str,
    figsize: tuple[float, float],
) -> PlotFigure:
    """Create scatter plot with plotly."""
    import plotly.graph_objects as go

    fig = go.Figure()

    normal = df[~df["is_outlier"]]
    outliers = df[df["is_outlier"]]

    color_map = {2: "#1f77b4", 3: "#ff7f0e", 4: "#2ca02c", 5: "#d62728", 6: "#9467bd"}

    if color_by == "horizon":
        for h in sorted(normal["horizon"].unique()):
            sub = normal[normal["horizon"] == h]
            fig.add_trace(
                go.Scatter(
                    x=sub["abs_entry_divergence"],
                    y=sub["return"],
                    mode="markers",
                    name=f"M+{h}",
                    marker={
                        "color": color_map.get(h, "#333"),
                        "opacity": 0.6,
                        "size": 7,
                    },
                    hovertemplate=(
                        "Divergence: %{x:.2f}<br>"
                        "Return: %{y:.2f}<br>"
                        f"Horizon: M+{h}<br>"
                        "<extra></extra>"
                    ),
                )
            )
    elif color_by == "direction":
        for direction, color in [("long", "#2ca02c"), ("short", "#d62728")]:
            sub = normal[normal["direction"] == direction]
            if len(sub) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=sub["abs_entry_divergence"],
                        y=sub["return"],
                        mode="markers",
                        name=direction,
                        marker={"color": color, "opacity": 0.6, "size": 7},
                    )
                )
    else:
        fig.add_trace(
            go.Scatter(
                x=normal["abs_entry_divergence"],
                y=normal["return"],
                mode="markers",
                name="Data",
                marker={"opacity": 0.6, "size": 7},
            )
        )

    if highlight_outliers and len(outliers) > 0:
        fig.add_trace(
            go.Scatter(
                x=outliers["abs_entry_divergence"],
                y=outliers["return"],
                mode="markers",
                name="Outliers",
                marker={
                    "color": "#d62728",
                    "symbol": "x",
                    "size": 12,
                    "line": {"width": 2},
                },
            )
        )

    if show_regression and len(df) > 2:
        x_arr = df["abs_entry_divergence"].values
        y_arr = df["return"].values
        x_line, y_line, ci_lower, ci_upper, _slope, _intercept, r_value = (
            _compute_regression_ci(x_arr, y_arr, ci_level)
        )

        if show_ci:
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=ci_upper,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=ci_lower,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(255,0,0,0.15)",
                    name=f"{int(ci_level * 100)}% CI",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name=f"OLS (R\u00b2={r_value**2:.3f})",
                line={"color": "red", "dash": "dash", "width": 2},
            )
        )

    fig.add_hline(y=0, line_dash="solid", line_color="gray", opacity=0.5)

    width, height = int(figsize[0] * 80), int(figsize[1] * 80)
    fig.update_layout(
        title=title,
        xaxis_title="Entry Divergence (absolute)",
        yaxis_title="Convergence Return",
        width=width,
        height=height,
    )

    return fig


def _scatter_faceted_plotly(
    df: pd.DataFrame,
    horizons: list[int],
    color_by: str,
    show_regression: bool,
    show_ci: bool,
    ci_level: float,
    highlight_outliers: bool,
    title: str,
    figsize: tuple[float, float],
) -> PlotFigure:
    """Create faceted scatter plots by horizon with plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n = len(horizons)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=[f"M+{h}" for h in horizons],
    )

    for idx, h in enumerate(horizons):
        row = idx // ncols + 1
        col = idx % ncols + 1
        sub = df[df["horizon"] == h]
        if len(sub) == 0:
            continue

        normal = sub[~sub["is_outlier"]]
        outliers_sub = sub[sub["is_outlier"]]

        fig.add_trace(
            go.Scatter(
                x=normal["abs_entry_divergence"],
                y=normal["return"],
                mode="markers",
                showlegend=False,
                marker={"opacity": 0.6, "size": 6},
            ),
            row=row,
            col=col,
        )

        if highlight_outliers and len(outliers_sub) > 0:
            fig.add_trace(
                go.Scatter(
                    x=outliers_sub["abs_entry_divergence"],
                    y=outliers_sub["return"],
                    mode="markers",
                    showlegend=False,
                    marker={
                        "color": "#d62728",
                        "symbol": "x",
                        "size": 10,
                        "line": {"width": 2},
                    },
                ),
                row=row,
                col=col,
            )

        if show_regression and len(sub) > 2:
            x_arr = sub["abs_entry_divergence"].values
            y_arr = sub["return"].values
            x_line, y_line, ci_lower, ci_upper, _s, _i, r_value = (
                _compute_regression_ci(x_arr, y_arr, ci_level)
            )
            if show_ci:
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=ci_upper,
                        mode="lines",
                        line={"width": 0},
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=ci_lower,
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor="rgba(255,0,0,0.15)",
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=col,
                )
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    showlegend=False,
                    line={"color": "red", "dash": "dash", "width": 1.5},
                    name=f"R\u00b2={r_value**2:.3f}",
                ),
                row=row,
                col=col,
            )

    width, height = int(figsize[0] * 80 * ncols), int(figsize[1] * 80 * nrows)
    fig.update_layout(title=title, width=width, height=height)
    return fig


def plot_rolling_metrics(
    panel: DivergencePanel,
    *,
    metrics: list[str] | None = None,
    window: int = 252,
    show_breaks: bool = True,
    break_dates: list[str] | None = None,
    regime_shading: bool = True,
    title: str | None = None,
    backend: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> PlotFigure:
    """
    Plot rolling relationship metrics over time.

    Computes rolling statistics between fundamental_value and forward_value,
    plus divergence-based metrics.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    metrics : list[str], optional
        Metrics to plot. Default: ["correlation", "beta", "r_squared"]
        Supported: "correlation", "beta", "r_squared", "volatility",
                   "hit_rate", "avg_return", "sharpe"
    window : int, default 252
        Rolling window size in observations
    show_breaks : bool, default True
        Draw vertical lines at break_dates
    break_dates : list[str], optional
        Manually specified break dates to mark
    regime_shading : bool, default True
        Add alternating background shading between break dates
    title : str, optional
        Plot title
    backend : str, optional
        Plotting backend
    figsize : tuple, optional
        Figure size

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure
    """
    config = get_config()
    backend = backend or config.default_backend
    check_backend(backend)

    if figsize is None:
        w, h = config.default_figsize
        figsize = (w, h * 1.5)

    if metrics is None:
        metrics = ["correlation", "beta", "r_squared"]

    if title is None:
        title = f"Rolling Relationship Metrics (window={window})"

    df = panel.to_dataframe()

    if "divergence" not in df.columns:
        raise ValueError("Panel must have 'divergence' column")

    df = df.sort_values("observation_date")

    has_fundamental = "fundamental_value" in df.columns
    has_forward = "forward_value" in df.columns

    agg_cols: dict[str, str] = {"divergence": "mean"}
    if has_fundamental:
        agg_cols["fundamental_value"] = "mean"
    if has_forward:
        agg_cols["forward_value"] = "mean"

    daily = df.groupby("observation_date").agg(agg_cols)
    div = daily["divergence"]

    import warnings as _warnings

    rolling_data: dict[str, pd.Series] = {}

    if has_fundamental and has_forward:
        fund = daily["fundamental_value"]
        fwd = daily["forward_value"]

        if "correlation" in metrics:
            rolling_data["correlation"] = fund.rolling(window).corr(fwd)

        if "beta" in metrics:
            cov = fund.rolling(window).cov(fwd)
            var = fwd.rolling(window).var()
            rolling_data["beta"] = cov / var.replace(0, np.nan)

        if "r_squared" in metrics:
            corr = fund.rolling(window).corr(fwd)
            rolling_data["r_squared"] = corr**2
    else:
        for m in ["correlation", "beta", "r_squared"]:
            if m in metrics:
                _warnings.warn(
                    f"Column 'fundamental_value' or 'forward_value' not found in panel — "
                    f"skipping metric '{m}'.",
                    UserWarning,
                    stacklevel=3,
                )

    if "volatility" in metrics:
        rolling_data["volatility"] = div.rolling(window).std()

    if "hit_rate" in metrics:
        div_change = div.diff()
        rolling_data["hit_rate"] = (div_change < 0).rolling(window).mean() * 100

    if "avg_return" in metrics:
        abs_div = div.abs()
        rolling_data["avg_return"] = -abs_div.diff().rolling(window).mean()

    if "sharpe" in metrics:
        ret = -div.abs().diff()
        rolling_data["sharpe"] = ret.rolling(window).mean() / ret.rolling(window).std()

    rolling_df = pd.DataFrame(rolling_data, index=daily.index).dropna(how="all")

    if len(rolling_df) == 0:
        raise ValueError(f"Insufficient data for rolling window of {window}")

    parsed_breaks: list[pd.Timestamp] = []
    if break_dates:
        for d in break_dates:
            try:
                parsed_breaks.append(pd.Timestamp(d))
            except Exception:
                pass

    if backend == "matplotlib":
        return _rolling_matplotlib(
            rolling_df,
            metrics,
            title,
            figsize,
            show_breaks,
            parsed_breaks,
            regime_shading,
        )
    else:
        return _rolling_plotly(
            rolling_df,
            metrics,
            title,
            figsize,
            show_breaks,
            parsed_breaks,
            regime_shading,
        )


def _rolling_matplotlib(
    df: pd.DataFrame,
    metrics: list[str],
    title: str,
    figsize: tuple[float, float],
    show_breaks: bool,
    break_dates: list[pd.Timestamp],
    regime_shading: bool,
) -> PlotFigure:
    """Create rolling metrics plot with matplotlib."""
    import matplotlib.pyplot as plt

    available_metrics = [m for m in metrics if m in df.columns]
    n_metrics = len(available_metrics)
    if n_metrics == 0:
        raise ValueError(f"None of the requested metrics could be computed: {metrics}")

    fig, axes = plt.subplots(n_metrics, 1, figsize=figsize, sharex=True)
    if n_metrics == 1:
        axes = [axes]

    colors = {
        "correlation": "#1f77b4",
        "beta": "#ff7f0e",
        "r_squared": "#2ca02c",
        "volatility": "#d62728",
        "hit_rate": "#9467bd",
        "avg_return": "#8c564b",
        "sharpe": "#e377c2",
    }

    # Human-readable y-axis labels for each metric
    _metric_ylabels: dict[str, str] = {
        "correlation": "Rolling IC\n(Pearson corr)",
        "beta": "OLS Beta\n(div→conv)",
        "r_squared": "R² (fit)",
        "volatility": "Divergence\nVolatility",
        "hit_rate": "Hit Rate (%)",
        "avg_return": "Avg Return",
        "sharpe": "Sharpe Ratio",
    }
    # Reference line annotations for each metric
    _metric_refs: dict[str, list[tuple[float, str]]] = {
        "correlation": [(0.5, "0.5 threshold")],
        "r_squared": [(0.25, "R²=0.25")],
        "hit_rate": [(50.0, "50% break-even")],
    }

    for ax, metric in zip(axes, available_metrics, strict=False):
        series = df[metric].dropna()
        ax.plot(
            series.index,
            series.values,
            color=colors.get(metric, "#333333"),
            linewidth=1.5,
        )
        mean_val = series.mean()
        ax.axhline(y=mean_val, color="gray", linestyle="--", alpha=0.5)
        ax.set_ylabel(_metric_ylabels.get(metric, metric.replace("_", " ").title()))
        ax.grid(True, alpha=0.3)

        if metric == "hit_rate":
            ax.set_ylim(0, 100)
        elif metric in ("correlation", "r_squared"):
            ax.set_ylim(-1.1, 1.1)

        # Annotate reference lines with value and meaning
        if metric in _metric_refs and len(series) > 0:
            x_pos = series.index[-1]
            for ref_val, ref_label in _metric_refs[metric]:
                ax.axhline(y=ref_val, color="red", linestyle=":", alpha=0.6)
                ax.annotate(
                    ref_label,
                    xy=(x_pos, ref_val),
                    xytext=(-5, 3),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=7,
                    color="red",
                    alpha=0.8,
                )

        if show_breaks and break_dates:
            for bd in break_dates:
                ax.axvline(x=bd, color="red", linestyle="--", linewidth=1.2, alpha=0.8)

        if regime_shading and break_dates and len(series) > 0:
            dates = [series.index.min()] + sorted(break_dates) + [series.index.max()]
            for i in range(0, len(dates) - 1, 2):
                ax.axvspan(dates[i], dates[i + 1], alpha=0.05, color="#cccccc")

    axes[-1].set_xlabel("Date")
    axes[0].set_title(title)

    plt.tight_layout()
    return fig


def _rolling_plotly(
    df: pd.DataFrame,
    metrics: list[str],
    title: str,
    figsize: tuple[float, float],
    show_breaks: bool,
    break_dates: list[pd.Timestamp],
    regime_shading: bool,
) -> PlotFigure:
    """Create rolling metrics plot with plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    available_metrics = [m for m in metrics if m in df.columns]
    n_metrics = len(available_metrics)
    if n_metrics == 0:
        raise ValueError(f"None of the requested metrics could be computed: {metrics}")

    fig = make_subplots(
        rows=n_metrics,
        cols=1,
        shared_xaxes=True,
        subplot_titles=[m.replace("_", " ").title() for m in available_metrics],
    )

    colors = {
        "correlation": "#1f77b4",
        "beta": "#ff7f0e",
        "r_squared": "#2ca02c",
        "volatility": "#d62728",
        "hit_rate": "#9467bd",
        "avg_return": "#8c564b",
        "sharpe": "#e377c2",
    }

    for i, metric in enumerate(available_metrics, 1):
        series = df[metric].dropna()
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=metric,
                line={"color": colors.get(metric, "#333333")},
            ),
            row=i,
            col=1,
        )

    shapes = []
    if show_breaks and break_dates:
        for bd in break_dates:
            shapes.append(
                {
                    "type": "line",
                    "x0": bd,
                    "x1": bd,
                    "y0": 0,
                    "y1": 1,
                    "xref": "x",
                    "yref": "paper",
                    "line": {"color": "red", "dash": "dash", "width": 1.5},
                }
            )

    width, height = int(figsize[0] * 80), int(figsize[1] * 80)
    fig.update_layout(
        title=title,
        width=width,
        height=height,
        showlegend=False,
        shapes=shapes,
    )

    return fig


def _plot_panel_summary_plotly(
    panel: DivergencePanel,
    *,
    current_cohort: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (16, 12),
) -> PlotFigure:
    """Plotly implementation of the 2x3 panel summary dashboard."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    dashboard_title = title or "Divergence Panel Summary Dashboard"
    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "Coverage Heatmap",
            "Divergence Over Time",
            "Distribution by Horizon",
            "Convergence Funnel",
            "Cohort Spaghetti",
            "Divergence vs Return",
        ),
        horizontal_spacing=0.1,
        vertical_spacing=0.15,
    )

    df = panel.to_dataframe()

    # --- (0,0): Coverage heatmap ---
    df_copy = df.copy()
    df_copy["year_month"] = (
        pd.to_datetime(df_copy["observation_date"]).dt.to_period("M").astype(str)
    )
    coverage = (
        df_copy.groupby(["year_month", "relative_horizon"]).size().unstack(fill_value=0)
    )
    fig.add_trace(
        go.Heatmap(
            z=coverage.values.T.tolist(),
            x=coverage.index.tolist(),
            y=[f"M+{h}" for h in coverage.columns],
            colorscale="YlGn",
            showscale=True,
            name="Coverage",
        ),
        row=1,
        col=1,
    )

    # --- (0,1): Divergence time series ---
    daily_div = df.groupby("observation_date")["divergence"].mean().reset_index()
    fig.add_trace(
        go.Scatter(
            x=daily_div["observation_date"],
            y=daily_div["divergence"],
            mode="lines",
            line={"color": "#1f77b4", "width": 1},
            fill="tozeroy",
            fillcolor="rgba(31,119,180,0.2)",
            name="Mean Divergence",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line_color="gray", line_dash="dash", opacity=0.5, row=1, col=2)

    if current_cohort is not None:
        try:
            coh = panel.get_cohort(current_cohort)
            path = coh.convergence_path
            if len(path) > 0:
                last_date = path["observation_date"].max()
                fig.add_vline(
                    x=str(last_date),
                    line_color="red",
                    line_dash="dash",
                    annotation_text=f"Current: {current_cohort}",
                    row=1,
                    col=2,
                )
        except Exception:
            pass

    # --- (0,2): Distribution by horizon (box plots) ---
    horizons_sorted = sorted(df["relative_horizon"].unique())
    for h in horizons_sorted:
        vals = df[df["relative_horizon"] == h]["divergence"].dropna()
        fig.add_trace(
            go.Box(
                y=vals.tolist(),
                name=f"M+{h}",
                showlegend=False,
                marker_color="#1f77b4",
            ),
            row=1,
            col=3,
        )
    fig.add_hline(y=0, line_color="gray", line_dash="dash", opacity=0.5, row=1, col=3)

    # --- (1,0): Convergence funnel ---
    try:
        cohorts_obj = panel.as_cohorts()
        complete = cohorts_obj.filter_complete()
        if complete.n_cohorts >= 3:
            analysis = complete.analyze_convergence()
            funnel_df = analysis.to_dataframe()
            f_horizons = sorted(funnel_df["horizon"].values, reverse=True)
            f_means = [
                float(funnel_df[funnel_df["horizon"] == h]["mean_divergence"].values[0])
                for h in f_horizons
            ]
            f_stds = [
                float(funnel_df[funnel_df["horizon"] == h]["std_divergence"].values[0])
                for h in f_horizons
            ]
            fig.add_trace(
                go.Scatter(
                    x=[f"M+{h}" for h in f_horizons],
                    y=f_means,
                    mode="lines+markers",
                    line={"color": "#2c3e50", "width": 2},
                    name="Mean",
                ),
                row=2,
                col=1,
            )
            upper = [m + s for m, s in zip(f_means, f_stds, strict=False)]
            lower = [m - s for m, s in zip(f_means, f_stds, strict=False)]
            x_labels = [f"M+{h}" for h in f_horizons]
            fig.add_trace(
                go.Scatter(
                    x=x_labels + x_labels[::-1],
                    y=upper + lower[::-1],
                    fill="toself",
                    fillcolor="rgba(52,152,219,0.2)",
                    line={"color": "rgba(0,0,0,0)"},
                    showlegend=False,
                    name="±1σ",
                ),
                row=2,
                col=1,
            )
            if current_cohort is not None:
                try:
                    coh = panel.get_cohort(current_cohort)
                    path = coh.convergence_path
                    if len(path) > 0:
                        fig.add_trace(
                            go.Scatter(
                                x=[f"M+{h}" for h in path["relative_horizon"].values],
                                y=path["divergence"].tolist(),
                                mode="lines+markers",
                                line={"color": "#e74c3c", "width": 2},
                                name=f"Current: {current_cohort}",
                            ),
                            row=2,
                            col=1,
                        )
                except Exception:
                    pass
    except Exception:
        pass
    fig.add_hline(y=0, line_color="gray", line_dash="dash", opacity=0.5, row=2, col=1)

    # --- (1,1): Cohort spaghetti ---
    try:
        cohorts_obj2 = panel.as_cohorts()
        complete2 = cohorts_obj2.filter_complete()
        if complete2.n_cohorts > 0:
            sorted_cohorts = sorted(
                complete2, key=lambda c: c.target_period, reverse=True
            )
            for cohort in sorted_cohorts[:10]:
                path = cohort.convergence_path
                if len(path) == 0:
                    continue
                is_cur = (
                    current_cohort is not None
                    and cohort.target_period == current_cohort
                )
                fig.add_trace(
                    go.Scatter(
                        x=[f"M+{h}" for h in path["relative_horizon"].values],
                        y=path["divergence"].tolist(),
                        mode="lines",
                        line={
                            "color": "#e74c3c" if is_cur else "rgba(149,165,166,0.5)",
                            "width": 2.0 if is_cur else 0.8,
                        },
                        showlegend=is_cur,
                        name=cohort.target_period if is_cur else "",
                    ),
                    row=2,
                    col=2,
                )
    except Exception:
        pass
    fig.add_hline(y=0, line_color="gray", line_dash="dash", opacity=0.5, row=2, col=2)

    # --- (1,2): Divergence vs return scatter ---
    try:
        cohorts_obj3 = panel.as_cohorts()
        scatter_x: list[float] = []
        scatter_y: list[float] = []
        for cohort in cohorts_obj3.filter_complete():
            for h in [2, 3, 4]:
                entry_div = cohort.divergence_at_horizon(h)
                if entry_div is None:
                    continue
                exit_div = cohort.divergence_at_horizon(1) or 0.0
                ret = abs(entry_div) - abs(exit_div)
                scatter_x.append(abs(entry_div))
                scatter_y.append(ret)
        if scatter_x:
            fig.add_trace(
                go.Scatter(
                    x=scatter_x,
                    y=scatter_y,
                    mode="markers",
                    marker={"color": "#1f77b4", "size": 5, "opacity": 0.5},
                    name="Divergence vs Return",
                    showlegend=False,
                ),
                row=2,
                col=3,
            )
            if len(scatter_x) > 2:
                x_arr = np.array(scatter_x)
                y_arr = np.array(scatter_y)
                slope = float(np.polyfit(x_arr, y_arr, 1)[0])
                intercept = float(np.polyfit(x_arr, y_arr, 1)[1])
                x_line = np.linspace(x_arr.min(), x_arr.max(), 50)
                fig.add_trace(
                    go.Scatter(
                        x=x_line.tolist(),
                        y=(slope * x_line + intercept).tolist(),
                        mode="lines",
                        line={"color": "red", "dash": "dash", "width": 1.5},
                        showlegend=False,
                        name="Trend",
                    ),
                    row=2,
                    col=3,
                )
    except Exception:
        pass
    fig.add_hline(y=0, line_color="gray", line_dash="dash", opacity=0.5, row=2, col=3)

    fig.update_layout(
        title_text=dashboard_title,
        width=width,
        height=height,
        showlegend=True,
    )
    return fig


def plot_panel_summary(
    panel: DivergencePanel,
    *,
    current_cohort: str | None = None,
    title: str | None = None,
    backend: str | None = None,
    figsize: tuple[float, float] = (16, 12),
) -> PlotFigure:
    """
    Create a 2x3 dashboard-style EDA summary with multiple subplots.

    Layout (2 rows x 3 columns):

    - (0,0): Coverage heatmap
    - (0,1): Divergence time series
    - (0,2): Distribution by horizon
    - (1,0): Convergence funnel
    - (1,1): Cohort spaghetti
    - (1,2): Divergence vs return scatter

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    current_cohort : str, optional
        Target period to highlight as current (e.g., "2025-03")
    title : str, optional
        Dashboard title
    backend : str or None, optional
        ``'matplotlib'`` or ``'plotly'``. If ``None``, uses the configured
        default (see :func:`~py_signals.visualization.config.get_config`).
    figsize : tuple, default (16, 12)
        Figure size in inches (width, height). For plotly, dimensions are
        scaled by 80 px/in.

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        Dashboard figure with multiple subplots.

    Examples
    --------
    >>> from py_signals.visualization import plot_panel_summary
    >>> fig = plot_panel_summary(panel)
    >>> fig = plot_panel_summary(panel, backend="plotly")
    """
    backend = check_backend(backend)

    if backend == "plotly":
        return _plot_panel_summary_plotly(
            panel, current_cohort=current_cohort, title=title, figsize=figsize
        )

    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    df = panel.to_dataframe()

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.35)

    # --- (0,0): Coverage heatmap ---
    ax00 = fig.add_subplot(gs[0, 0])
    df_copy = df.copy()
    df_copy["year_month"] = (
        pd.to_datetime(df_copy["observation_date"]).dt.to_period("M").astype(str)
    )
    coverage = (
        df_copy.groupby(["year_month", "relative_horizon"]).size().unstack(fill_value=0)
    )
    im = ax00.imshow(coverage.T.values, aspect="auto", cmap="YlGn")
    ax00.set_yticks(range(len(coverage.columns)))
    ax00.set_yticklabels([f"M+{h}" for h in coverage.columns], fontsize=8)
    n_ticks = min(8, len(coverage.index))
    step = max(1, len(coverage.index) // n_ticks)
    ax00.set_xticks(range(0, len(coverage.index), step))
    ax00.set_xticklabels(coverage.index[::step], rotation=45, ha="right", fontsize=7)
    ax00.set_title("Coverage Heatmap", fontsize=10)
    ax00.set_xlabel("Month", fontsize=8)
    ax00.set_ylabel("Horizon", fontsize=8)
    plt.colorbar(im, ax=ax00, label="Count")

    # --- (0,1): Divergence time series ---
    ax01 = fig.add_subplot(gs[0, 1])
    daily_div = df.groupby("observation_date")["divergence"].mean()
    ax01.plot(daily_div.index, daily_div.values, linewidth=1, color="#1f77b4")
    ax01.fill_between(daily_div.index, daily_div.values, alpha=0.3)
    ax01.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax01.set_title("Divergence Over Time", fontsize=10)
    ax01.set_xlabel("Date", fontsize=8)
    ax01.set_ylabel("Divergence", fontsize=8)
    ax01.tick_params(axis="x", rotation=30, labelsize=7)

    if current_cohort is not None:
        try:
            coh = panel.get_cohort(current_cohort)
            path = coh.convergence_path
            if len(path) > 0:
                ax01.axvline(
                    x=path["observation_date"].max(),
                    color="red",
                    linestyle="--",
                    linewidth=1.5,
                    label=f"Current: {current_cohort}",
                )
                ax01.legend(fontsize=7)
        except Exception:
            pass

    # --- (0,2): Distribution by horizon ---
    ax02 = fig.add_subplot(gs[0, 2])
    horizons_sorted = sorted(df["relative_horizon"].unique())
    box_data = [
        df[df["relative_horizon"] == h]["divergence"].dropna() for h in horizons_sorted
    ]
    ax02.boxplot(box_data, tick_labels=[f"M+{h}" for h in horizons_sorted])
    ax02.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax02.set_title("Distribution by Horizon", fontsize=10)
    ax02.set_xlabel("Horizon", fontsize=8)
    ax02.set_ylabel("Divergence", fontsize=8)
    ax02.tick_params(labelsize=7)

    # --- (1,0): Convergence funnel ---
    ax10 = fig.add_subplot(gs[1, 0])
    try:
        cohorts_obj = panel.as_cohorts()
        complete = cohorts_obj.filter_complete()
        if complete.n_cohorts >= 3:
            from scipy import stats as _stats

            analysis = complete.analyze_convergence()
            funnel_df = analysis.to_dataframe()
            f_horizons = sorted(funnel_df["horizon"].values, reverse=True)
            f_means = np.array(
                [
                    funnel_df[funnel_df["horizon"] == h]["mean_divergence"].values[0]
                    for h in f_horizons
                ]
            )
            f_stds = np.array(
                [
                    funnel_df[funnel_df["horizon"] == h]["std_divergence"].values[0]
                    for h in f_horizons
                ]
            )
            for lower_pct, upper_pct in [(5, 95), (25, 75)]:
                lower_z = _stats.norm.ppf(lower_pct / 100)
                upper_z = _stats.norm.ppf(upper_pct / 100)
                ax10.fill_between(
                    f_horizons,
                    f_means + lower_z * f_stds,
                    f_means + upper_z * f_stds,
                    alpha=0.15 if (upper_pct - lower_pct) > 50 else 0.25,
                    color="#3498db",
                )
            ax10.plot(
                f_horizons,
                f_means,
                color="#2c3e50",
                linewidth=2,
                marker="o",
                markersize=3,
                label="Mean",
            )
            if current_cohort is not None:
                try:
                    coh = panel.get_cohort(current_cohort)
                    path = coh.convergence_path
                    if len(path) > 0:
                        ax10.plot(
                            path["relative_horizon"].values,
                            path["divergence"].values,
                            color="#e74c3c",
                            linewidth=2,
                            marker="s",
                            markersize=4,
                            label=f"Current: {current_cohort}",
                        )
                        ax10.legend(fontsize=7)
                except Exception:
                    pass
            ax10.invert_xaxis()
            ax10.set_xticks(f_horizons)
            ax10.set_xticklabels([f"M+{h}" for h in f_horizons], fontsize=7)
        else:
            ax10.text(
                0.5,
                0.5,
                "Insufficient\ncomplete cohorts",
                transform=ax10.transAxes,
                ha="center",
                va="center",
            )
    except Exception as e:
        ax10.text(
            0.5,
            0.5,
            f"Funnel unavailable\n{e}",
            transform=ax10.transAxes,
            ha="center",
            va="center",
            fontsize=7,
        )
    ax10.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax10.set_title("Convergence Funnel", fontsize=10)
    ax10.set_xlabel("Horizon", fontsize=8)
    ax10.set_ylabel("Divergence", fontsize=8)

    # --- (1,1): Cohort spaghetti ---
    ax11 = fig.add_subplot(gs[1, 1])
    try:
        cohorts_obj = panel.as_cohorts()
        complete = cohorts_obj.filter_complete()
        if complete.n_cohorts > 0:
            sorted_cohorts = sorted(
                complete, key=lambda c: c.target_period, reverse=True
            )
            plot_cohorts = sorted_cohorts[:10]
            horizon_values: dict[int, list[float]] = {}
            for cohort in plot_cohorts:
                path = cohort.convergence_path
                if len(path) == 0:
                    continue
                is_current = (
                    current_cohort is not None
                    and cohort.target_period == current_cohort
                )
                ax11.plot(
                    path["relative_horizon"].values,
                    path["divergence"].values,
                    color="#e74c3c" if is_current else "#95a5a6",
                    linewidth=2.0 if is_current else 0.8,
                    alpha=1.0 if is_current else 0.5,
                )
                for h, d in zip(
                    path["relative_horizon"].values,
                    path["divergence"].values,
                    strict=False,
                ):
                    horizon_values.setdefault(int(h), []).append(float(d))
            if horizon_values:
                mh = sorted(horizon_values.keys())
                md = [np.mean(horizon_values[h]) for h in mh]
                ax11.plot(
                    mh, md, color="black", linewidth=1.5, linestyle="--", label="Mean"
                )
                ax11.invert_xaxis()
                ax11.set_xticks(mh)
                ax11.set_xticklabels([f"M+{h}" for h in mh], fontsize=7)
                ax11.legend(fontsize=7)
        else:
            ax11.text(
                0.5,
                0.5,
                "No complete cohorts",
                transform=ax11.transAxes,
                ha="center",
                va="center",
            )
    except Exception as e:
        ax11.text(
            0.5,
            0.5,
            f"Spaghetti unavailable\n{e}",
            transform=ax11.transAxes,
            ha="center",
            va="center",
            fontsize=7,
        )
    ax11.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax11.set_title("Cohort Spaghetti", fontsize=10)
    ax11.set_xlabel("Horizon", fontsize=8)
    ax11.set_ylabel("Divergence", fontsize=8)

    # --- (1,2): Divergence vs return scatter ---
    ax12 = fig.add_subplot(gs[1, 2])
    try:
        cohorts_obj = panel.as_cohorts()
        scatter_data = []
        for cohort in cohorts_obj.filter_complete():
            for h in [2, 3, 4]:
                entry_div = cohort.divergence_at_horizon(h)
                if entry_div is None:
                    continue
                exit_div = cohort.divergence_at_horizon(1)
                if exit_div is None:
                    exit_div = 0.0
                ret = abs(entry_div) - abs(exit_div)
                scatter_data.append({"abs_div": abs(entry_div), "return": ret})
        if scatter_data:
            sc_df = pd.DataFrame(scatter_data)
            ax12.scatter(sc_df["abs_div"], sc_df["return"], alpha=0.5, s=20)
            if len(sc_df) > 2:
                slope, intercept, r_value, _, _ = scipy_stats.linregress(
                    sc_df["abs_div"], sc_df["return"]
                )
                x_line = np.linspace(sc_df["abs_div"].min(), sc_df["abs_div"].max(), 50)
                ax12.plot(
                    x_line,
                    slope * x_line + intercept,
                    "r--",
                    linewidth=1.5,
                    label=f"R\u00b2={r_value**2:.3f}",
                )
                ax12.legend(fontsize=7)
        else:
            ax12.text(
                0.5,
                0.5,
                "No scatter data",
                transform=ax12.transAxes,
                ha="center",
                va="center",
            )
    except Exception as e:
        ax12.text(
            0.5,
            0.5,
            f"Scatter unavailable\n{e}",
            transform=ax12.transAxes,
            ha="center",
            va="center",
            fontsize=7,
        )
    ax12.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax12.set_title("Divergence vs Return", fontsize=10)
    ax12.set_xlabel("Entry Divergence (abs)", fontsize=8)
    ax12.set_ylabel("Convergence Return", fontsize=8)

    dashboard_title = title or "Divergence Panel Summary Dashboard"
    fig.suptitle(dashboard_title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_vintage_audit(
    panel: Any,
    *,
    show_lag_distribution: bool = True,
    show_violations: bool = True,
    show_freshness_timeline: bool = True,
    title: str | None = None,
    backend: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> PlotFigure:
    """
    Vintage integrity audit visualization.

    Accepts a DivergencePanel (preferred) or a VintagedForecast (legacy).
    Extracts observation_date and data_vintage from the object's DataFrame.

    Parameters
    ----------
    panel : DivergencePanel or VintagedForecast
        Data to audit. Must have observation_date and data_vintage columns.
    show_lag_distribution : bool, default True
        Show histogram of vintage lag days
    show_violations : bool, default True
        Highlight vintage violations (data_vintage > observation_date)
    show_freshness_timeline : bool, default True
        Show data freshness (average lag) over time
    title : str, optional
        Plot title
    backend : str, optional
        Plotting backend
    figsize : tuple, optional
        Figure size

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure
    """
    config = get_config()
    backend = backend or config.default_backend
    check_backend(backend)

    if figsize is None:
        figsize = (config.default_figsize[0], config.default_figsize[1] * 1.3)

    if title is None:
        title = "Vintage Audit Report"

    df = panel.to_dataframe()

    required = {"observation_date", "data_vintage"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"DataFrame must have columns: {missing}. "
            "Ensure data was built with data_vintage tracking."
        )

    df = df.copy()
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    df["data_vintage"] = pd.to_datetime(df["data_vintage"])
    df["vintage_lag_days"] = (df["observation_date"] - df["data_vintage"]).dt.days
    df["is_violation"] = df["vintage_lag_days"] < 0

    if backend == "matplotlib":
        return _vintage_audit_matplotlib(
            df,
            title,
            figsize,
            show_lag_distribution,
            show_violations,
            show_freshness_timeline,
        )
    else:
        return _vintage_audit_plotly(
            df,
            title,
            figsize,
            show_lag_distribution,
            show_violations,
            show_freshness_timeline,
        )


def _vintage_audit_matplotlib(
    df: pd.DataFrame,
    title: str,
    figsize: tuple[float, float],
    show_lag_distribution: bool,
    show_violations: bool,
    show_freshness_timeline: bool,
) -> PlotFigure:
    """Create vintage audit plot with matplotlib."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    violations = df[df["is_violation"]] if show_violations else df.iloc[0:0]
    valid = df[~df["is_violation"]] if show_violations else df

    # 1. Timeline scatter (top left)
    ax1 = axes[0, 0]
    ax1.scatter(
        valid["observation_date"],
        valid["data_vintage"],
        alpha=0.3,
        s=10,
        color="#2ca02c",
        label="Valid",
    )
    if show_violations and len(violations) > 0:
        ax1.scatter(
            violations["observation_date"],
            violations["data_vintage"],
            alpha=0.8,
            s=30,
            color="#d62728",
            marker="x",
            label="Violation",
        )
    min_date = df["observation_date"].min()
    max_date = df["observation_date"].max()
    ax1.plot(
        [min_date, max_date], [min_date, max_date], "k--", alpha=0.5, label="Same-day"
    )
    ax1.set_xlabel("Observation Date")
    ax1.set_ylabel("Data Vintage")
    ax1.set_title("Observation vs Data Vintage")
    ax1.legend(loc="lower right", fontsize=8)

    # 2. Lag distribution (top right)
    ax2 = axes[0, 1]
    if show_lag_distribution:
        ax2.hist(
            df["vintage_lag_days"],
            bins=30,
            alpha=0.7,
            color="#1f77b4",
            edgecolor="white",
        )
        ax2.axvline(x=0, color="red", linestyle="--", linewidth=2, label="No lag")
        ax2.axvline(
            x=df["vintage_lag_days"].mean(),
            color="orange",
            linestyle="-",
            linewidth=2,
            label=f"Mean: {df['vintage_lag_days'].mean():.1f}d",
        )
        ax2.set_xlabel("Vintage Lag (days)")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Vintage Lag Distribution")
        ax2.legend(fontsize=8)
    else:
        ax2.axis("off")

    # 3. Freshness timeline (bottom left)
    ax3 = axes[1, 0]
    if show_freshness_timeline:
        daily_lag = df.groupby("observation_date")["vintage_lag_days"].mean()
        ax3.plot(daily_lag.index, daily_lag.values, linewidth=1, color="#1f77b4")
        ax3.fill_between(daily_lag.index, daily_lag.values, alpha=0.3)
        ax3.axhline(y=0, color="red", linestyle="--", alpha=0.7)
        ax3.set_xlabel("Date")
        ax3.set_ylabel("Average Lag (days)")
        ax3.set_title("Data Freshness Over Time")
    else:
        ax3.axis("off")

    # 4. Summary stats (bottom right)
    ax4 = axes[1, 1]
    ax4.axis("off")

    n_violations = int(df["is_violation"].sum()) if show_violations else 0
    pct_violations = 100 * n_violations / len(df) if len(df) > 0 else 0

    stats_text = (
        f"Vintage Audit Summary\n"
        f"{'='*35}\n\n"
        f"Total Observations: {len(df):,}\n"
        f"Date Range: {df['observation_date'].min().date()} to\n"
        f"            {df['observation_date'].max().date()}\n\n"
        f"Vintage Lag Statistics:\n"
        f"  Mean: {df['vintage_lag_days'].mean():.1f} days\n"
        f"  Median: {df['vintage_lag_days'].median():.1f} days\n"
        f"  Min: {df['vintage_lag_days'].min():.0f} days\n"
        f"  Max: {df['vintage_lag_days'].max():.0f} days\n\n"
        f"Integrity Status:\n"
        f"  Violations: {n_violations:,} ({pct_violations:.2f}%)\n"
        f"  Status: {'VIOLATIONS FOUND' if n_violations > 0 else 'ALL VALID'}\n"
    )

    color = "mistyrose" if n_violations > 0 else "honeydew"
    ax4.text(
        0.1,
        0.9,
        stats_text,
        transform=ax4.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox={"boxstyle": "round", "facecolor": color, "alpha": 0.8},
    )

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    return fig


def _vintage_audit_plotly(
    df: pd.DataFrame,
    title: str,
    figsize: tuple[float, float],
    show_lag_distribution: bool,
    show_violations: bool,
    show_freshness_timeline: bool,
) -> PlotFigure:
    """Create vintage audit plot with plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    violations = df[df["is_violation"]] if show_violations else df.iloc[0:0]
    valid = df[~df["is_violation"]] if show_violations else df

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Observation vs Data Vintage",
            "Vintage Lag Distribution" if show_lag_distribution else "",
            "Data Freshness Over Time" if show_freshness_timeline else "",
            "Summary Statistics",
        ],
        specs=[
            [
                {"type": "scatter"},
                {"type": "histogram" if show_lag_distribution else "scatter"},
            ],
            [{"type": "scatter"}, {"type": "table"}],
        ],
    )

    fig.add_trace(
        go.Scatter(
            x=valid["observation_date"],
            y=valid["data_vintage"],
            mode="markers",
            marker={"size": 4, "color": "#2ca02c", "opacity": 0.3},
            name="Valid",
        ),
        row=1,
        col=1,
    )
    if show_violations and len(violations) > 0:
        fig.add_trace(
            go.Scatter(
                x=violations["observation_date"],
                y=violations["data_vintage"],
                mode="markers",
                marker={"size": 10, "color": "#d62728", "symbol": "x"},
                name="Violation",
            ),
            row=1,
            col=1,
        )

    if show_lag_distribution:
        fig.add_trace(
            go.Histogram(
                x=df["vintage_lag_days"], nbinsx=30, marker_color="#1f77b4", name="Lag"
            ),
            row=1,
            col=2,
        )

    if show_freshness_timeline:
        daily_lag = (
            df.groupby("observation_date")["vintage_lag_days"].mean().reset_index()
        )
        fig.add_trace(
            go.Scatter(
                x=daily_lag["observation_date"],
                y=daily_lag["vintage_lag_days"],
                mode="lines",
                line={"color": "#1f77b4"},
                name="Avg Lag",
            ),
            row=2,
            col=1,
        )

    n_violations = int(df["is_violation"].sum()) if show_violations else 0
    summary_data = {
        "Metric": ["Total Obs", "Mean Lag", "Median Lag", "Violations", "Status"],
        "Value": [
            f"{len(df):,}",
            f"{df['vintage_lag_days'].mean():.1f} days",
            f"{df['vintage_lag_days'].median():.1f} days",
            f"{n_violations:,} ({100 * n_violations / max(1, len(df)):.2f}%)",
            "VIOLATIONS" if n_violations > 0 else "VALID",
        ],
    }
    fig.add_trace(
        go.Table(
            header={"values": list(summary_data.keys())},
            cells={"values": list(summary_data.values())},
        ),
        row=2,
        col=2,
    )

    width, height = int(figsize[0] * 80), int(figsize[1] * 80)
    fig.update_layout(title=title, width=width, height=height, showlegend=True)

    return fig
