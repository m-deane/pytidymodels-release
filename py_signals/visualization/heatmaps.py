"""Heatmap visualizations for divergence analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.visualization.config import (
    DIVERGENCE_CMAP,
    PlotFigure,
    check_backend,
    create_figure,
    get_config,
)

if TYPE_CHECKING:
    from py_signals.analysis.timing import TimingAnalysis
    from py_signals.core.divergence_panel import DivergencePanel


def plot_divergence_heatmap(
    panel: DivergencePanel,
    *,
    x: str = "observation_date",
    y: str = "relative_horizon",
    value: str = "divergence",
    agg_func: str = "mean",
    cmap: str | None = None,
    center: float = 0,
    vmin: float | None = None,
    vmax: float | None = None,
    date_freq: str = "W",
    annotate: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    2D heatmap visualization of divergence across time and horizon.

    Useful for spotting systematic patterns across tenors and identifying
    regime changes or seasonal effects.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to visualize
    x : str, default "observation_date"
        Column for x-axis
    y : str, default "relative_horizon"
        Column for y-axis
    value : str, default "divergence"
        Column for heatmap values
    agg_func : str, default "mean"
        Aggregation function if multiple values per cell ("mean", "median", "max", "min")
    cmap : str, optional
        Colormap. Default uses DIVERGENCE_CMAP (red=negative, blue=positive)
    center : float, default 0
        Value to center colormap on
    vmin, vmax : float, optional
        Color scale limits. Auto-computed if not specified.
    date_freq : str, default "W"
        Frequency to aggregate dates ("D" = daily, "W" = weekly, "M" = monthly)
    annotate : bool, default False
        Show values in cells (can be slow for large heatmaps)
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size. Default (14, 8).
    backend : str, optional
        "matplotlib" or "plotly"

    Returns
    -------
    Figure
        Heatmap visualization

    Examples
    --------
    >>> fig = plot_divergence_heatmap(panel)
    >>> fig = plot_divergence_heatmap(
    ...     panel,
    ...     date_freq="M",
    ...     vmin=-5,
    ...     vmax=5,
    ...     annotate=True
    ... )
    """
    backend = check_backend(backend)
    config = get_config()

    if cmap is None:
        cmap = DIVERGENCE_CMAP

    if figsize is None:
        figsize = (14, 8)

    if title is None:
        title = f"Divergence Heatmap ({value} by {y})"

    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    # Aggregate by date frequency
    df = df.copy()
    if x == "observation_date":
        df["date_period"] = df["observation_date"].dt.to_period(date_freq)
    else:
        df["date_period"] = df[x]

    # Aggregate function
    agg_funcs = {"mean": "mean", "median": "median", "max": "max", "min": "min"}
    if agg_func not in agg_funcs:
        raise ValueError(f"agg_func must be one of {list(agg_funcs.keys())}")

    # Pivot to create heatmap matrix
    pivot_df = df.pivot_table(
        index=y, columns="date_period", values=value, aggfunc=agg_funcs[agg_func]
    )

    # Sort index (horizons) in descending order (M+6 at top)
    if y == "relative_horizon":
        pivot_df = pivot_df.sort_index(ascending=False)

    if backend == "matplotlib":
        return _plot_heatmap_matplotlib(
            pivot_df=pivot_df,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            annotate=annotate,
            title=title,
            figsize=figsize,
            config=config,
            y_label=y,
        )
    else:
        return _plot_heatmap_plotly(
            pivot_df=pivot_df,
            cmap=cmap,
            center=center,
            vmin=vmin,
            vmax=vmax,
            annotate=annotate,
            title=title,
            figsize=figsize,
            config=config,
            y_label=y,
        )


def _plot_heatmap_matplotlib(
    pivot_df: pd.DataFrame,
    cmap: str,
    center: float,
    vmin: float | None,
    vmax: float | None,
    annotate: bool,
    title: str,
    figsize: tuple[float, float],
    config: Any,
    y_label: str,
) -> PlotFigure:
    """Matplotlib implementation of heatmap."""
    import matplotlib.pyplot as plt

    fig, ax = create_figure(figsize=figsize, backend="matplotlib")

    # Capture caller's intent before assigning defaults
    caller_vmin, caller_vmax = vmin, vmax

    if vmin is None:
        vmin = float(pivot_df.min().min())
    if vmax is None:
        vmax = float(pivot_df.max().max())

    # Make symmetric around center when no explicit limits were provided
    if caller_vmin is None and caller_vmax is None:
        max_abs = max(abs(vmin - center), abs(vmax - center))
        vmin = center - max_abs
        vmax = center + max_abs

    # Create heatmap
    im = ax.imshow(
        pivot_df.values,
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    # Set ticks
    ax.set_xticks(range(len(pivot_df.columns)))
    ax.set_yticks(range(len(pivot_df.index)))

    # Format x-axis labels (dates)
    x_labels = [str(p) for p in pivot_df.columns]
    # Show every nth label to avoid crowding
    n_labels = 10
    step = max(1, len(x_labels) // n_labels)
    x_labels_sparse = [
        "" if i % step != 0 else label for i, label in enumerate(x_labels)
    ]
    ax.set_xticklabels(x_labels_sparse, rotation=45, ha="right")

    # Y-axis labels (horizons)
    if y_label == "relative_horizon":
        y_labels = [f"M+{int(h)}" for h in pivot_df.index]
    else:
        y_labels = [str(h) for h in pivot_df.index]
    ax.set_yticklabels(y_labels)

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Divergence")

    # Annotate cells
    if annotate:
        for i in range(len(pivot_df.index)):
            for j in range(len(pivot_df.columns)):
                val = pivot_df.iloc[i, j]
                if not np.isnan(val):
                    text_color = (
                        "white" if abs(val - center) > max_abs * 0.5 else "black"
                    )
                    ax.text(
                        j,
                        i,
                        f"{val:.1f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=8,
                    )

    ax.set_xlabel("Date")
    ax.set_ylabel("Horizon" if y_label == "relative_horizon" else y_label)
    ax.set_title(title)

    plt.tight_layout()
    return fig


def _plot_heatmap_plotly(
    pivot_df: pd.DataFrame,
    cmap: str,
    center: float,
    vmin: float | None,
    vmax: float | None,
    annotate: bool,
    title: str,
    figsize: tuple[float, float],
    config: Any,
    y_label: str,
) -> PlotFigure:
    """Plotly implementation of heatmap."""
    import plotly.graph_objects as go

    # Compute color limits
    if vmin is None:
        vmin = pivot_df.min().min()
    if vmax is None:
        vmax = pivot_df.max().max()

    # Format labels
    x_labels = [str(p) for p in pivot_df.columns]
    if y_label == "relative_horizon":
        y_labels = [f"M+{int(h)}" for h in pivot_df.index]
    else:
        y_labels = [str(h) for h in pivot_df.index]

    # Map colormap name to plotly
    plotly_cmap = "RdBu_r" if cmap == DIVERGENCE_CMAP else cmap

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_df.values,
            x=x_labels,
            y=y_labels,
            colorscale=plotly_cmap,
            zmid=center,
            zmin=vmin,
            zmax=vmax,
            text=pivot_df.values if annotate else None,
            texttemplate="%{text:.1f}" if annotate else None,
            hovertemplate=(
                "<b>Date</b>: %{x}<br>"
                "<b>Horizon</b>: %{y}<br>"
                "<b>Divergence</b>: %{z:.2f}<br>"
                "<extra></extra>"
            ),
            colorbar={"title": "Divergence"},
        )
    )

    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Horizon" if y_label == "relative_horizon" else y_label,
        width=width,
        height=height,
    )

    return fig


def plot_coverage_heatmap(
    panel: DivergencePanel,
    *,
    date_freq: str = "M",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot data coverage heatmap showing what data is available.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to analyze
    date_freq : str, default "M"
        Date aggregation frequency
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        Plotting backend

    Returns
    -------
    Figure
        Coverage heatmap showing observation counts
    """
    backend = check_backend(backend)

    if figsize is None:
        figsize = (14, 6)

    if title is None:
        title = "Data Coverage by Horizon and Date"

    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    df = df.copy()
    df["date_period"] = df["observation_date"].dt.to_period(date_freq)

    # Count observations per cell
    coverage = (
        df.groupby(["relative_horizon", "date_period"]).size().unstack(fill_value=0)
    )
    coverage = coverage.sort_index(ascending=False)

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, ax = create_figure(figsize=figsize, backend="matplotlib")

        im = ax.imshow(
            coverage.values,
            aspect="auto",
            cmap="YlGn",
            interpolation="nearest",
        )

        # Set ticks
        ax.set_xticks(range(len(coverage.columns)))
        ax.set_yticks(range(len(coverage.index)))

        x_labels = [str(p) for p in coverage.columns]
        step = max(1, len(x_labels) // 10)
        x_labels_sparse = [
            "" if i % step != 0 else label for i, label in enumerate(x_labels)
        ]
        ax.set_xticklabels(x_labels_sparse, rotation=45, ha="right")
        ax.set_yticklabels([f"M+{int(h)}" for h in coverage.index])

        cbar = fig.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Observation Count (integer)")

        ax.set_xlabel("Date")
        ax.set_ylabel("Horizon")
        ax.set_title(title)

        plt.tight_layout()
        return fig

    else:
        import plotly.graph_objects as go

        x_labels = [str(p) for p in coverage.columns]
        y_labels = [f"M+{int(h)}" for h in coverage.index]

        fig = go.Figure(
            data=go.Heatmap(
                z=coverage.values,
                x=x_labels,
                y=y_labels,
                colorscale="YlGn",
                hovertemplate=(
                    "<b>Date</b>: %{x}<br>"
                    "<b>Horizon</b>: %{y}<br>"
                    "<b>Count</b>: %{z}<br>"
                    "<extra></extra>"
                ),
                colorbar={"title": "Count"},
            )
        )

        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Horizon",
            width=width,
            height=height,
        )

        return fig


def plot_timing_heatmap(
    timing: TimingAnalysis | DivergencePanel,
    *,
    metrics: list[str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
    **optimal_timing_kwargs: Any,
) -> PlotFigure:
    """
    Heatmap of optimal-timing metrics across entry horizons.

    Visualises the ranking surface produced by :func:`optimal_timing` — one row
    per entry horizon and columns for the requested timing metrics. Accepts a
    pre-computed :class:`~py_signals.analysis.timing.TimingAnalysis` or a
    :class:`~py_signals.core.divergence_panel.DivergencePanel` (in which case
    ``optimal_timing`` is called first).

    Parameters
    ----------
    timing : TimingAnalysis or DivergencePanel
        Timing analysis result, or a panel to analyse.
    metrics : list[str], optional
        Metric columns to display. Default:
        ``["convergence_ratio", "hit_rate", "expected_return",
        "expected_convergence_days"]``.
    title : str, optional
        Plot title.
    figsize : tuple[float, float], optional
        Figure size. Default ``(10, 5)``.
    backend : str, optional
        ``"matplotlib"`` or ``"plotly"``.
    **optimal_timing_kwargs
        Forwarded to :func:`optimal_timing` when ``timing`` is a panel.

    Returns
    -------
    Figure
        Timing heatmap (matplotlib Axes figure or plotly Figure).

    Examples
    --------
    >>> from py_signals.analysis import optimal_timing
    >>> from py_signals.visualization import plot_timing_heatmap
    >>> analysis = optimal_timing(panel)
    >>> fig = plot_timing_heatmap(analysis)
    >>> fig = plot_timing_heatmap(panel, objective="hit_rate")
    """
    from py_signals.analysis.timing import TimingAnalysis, optimal_timing
    from py_signals.core.divergence_panel import DivergencePanel
    from py_signals.exceptions import ConfigurationError

    if isinstance(timing, DivergencePanel):
        analysis = optimal_timing(timing, **optimal_timing_kwargs)
    elif isinstance(timing, TimingAnalysis):
        analysis = timing
    else:
        raise ConfigurationError(
            "timing must be a TimingAnalysis or DivergencePanel instance",
            parameter="timing",
        )

    if metrics is None:
        metrics = [
            "convergence_ratio",
            "hit_rate",
            "expected_return",
            "expected_convergence_days",
        ]

    df = analysis.to_dataframe()
    missing = [m for m in metrics if m not in df.columns]
    if missing:
        raise ConfigurationError(
            f"Unknown timing metrics: {missing}. "
            f"Available: {sorted(df.columns.tolist())}",
            parameter="metrics",
        )

    matrix = df.set_index("horizon_label")[metrics].astype(float)
    # Best horizon at top for readability
    best_label = df.loc[df["horizon"] == analysis.best_horizon, "horizon_label"]
    best_label_str = str(best_label.iloc[0]) if len(best_label) else None
    if best_label_str in matrix.index:
        order = [best_label_str] + [i for i in matrix.index if i != best_label_str]
        matrix = matrix.reindex(order)

    backend = check_backend(backend)
    if figsize is None:
        figsize = (10, 5)
    if title is None:
        title = (
            f"Timing Heatmap (best={best_label_str}, "
            f"objective={analysis.objective.value})"
        )

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, ax = create_figure(figsize=figsize, backend="matplotlib")
        # Column-wise z-score so metrics on different scales are comparable
        z = matrix.copy()
        for col in z.columns:
            col_std = float(z[col].std(ddof=0))
            if col_std > 0:
                z[col] = (z[col] - float(z[col].mean())) / col_std
            else:
                z[col] = 0.0

        im = ax.imshow(
            z.values,
            aspect="auto",
            cmap="RdYlGn",
            interpolation="nearest",
        )
        ax.set_xticks(range(len(matrix.columns)))
        ax.set_yticks(range(len(matrix.index)))
        ax.set_xticklabels(list(matrix.columns), rotation=30, ha="right")
        ax.set_yticklabels(list(matrix.index))
        ax.set_xlabel("Metric")
        ax.set_ylabel("Entry horizon")
        ax.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(
                    j,
                    i,
                    f"{matrix.values[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )
        fig.colorbar(im, ax=ax, shrink=0.8, label="Column z-score")
        plt.tight_layout()
        return fig

    import plotly.graph_objects as go

    z = matrix.copy()
    for col in z.columns:
        col_std = float(z[col].std(ddof=0))
        if col_std > 0:
            z[col] = (z[col] - float(z[col].mean())) / col_std
        else:
            z[col] = 0.0

    text = [[f"{v:.2f}" for v in row] for row in matrix.values]
    fig = go.Figure(
        data=go.Heatmap(
            z=z.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale="RdYlGn",
            text=text,
            texttemplate="%{text}",
            hovertemplate=(
                "<b>Horizon</b>: %{y}<br>"
                "<b>Metric</b>: %{x}<br>"
                "<b>Value</b>: %{text}<br>"
                "<extra></extra>"
            ),
            colorbar={"title": "z-score"},
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Metric",
        yaxis_title="Entry horizon",
        width=int(figsize[0] * 80),
        height=int(figsize[1] * 80),
    )
    return fig
