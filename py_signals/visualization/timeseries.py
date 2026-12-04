"""Time series visualization for divergence data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from py_signals.visualization.config import (
    PlotFigure,
    check_backend,
    create_figure,
    get_config,
    get_horizon_color,
)

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel

# Perceptually distinct palette for up to 6 horizons
# M+1 (nearest, most certain) = red → M+6 (furthest) = purple
HORIZON_COLORS: dict[int, str] = {
    1: "#D32F2F",  # red
    2: "#F57C00",  # orange
    3: "#FBC02D",  # yellow
    4: "#388E3C",  # green
    5: "#1976D2",  # blue
    6: "#7B1FA2",  # purple
}


def plot_divergence_timeseries(
    panel: DivergencePanel,
    *,
    horizons: list[int] | None = None,
    show_bands: bool = True,
    band_window: int = 252,
    band_levels: list[float] | None = None,
    threshold_lines: list[float] | None = None,
    show_settlements: bool = True,
    regime_shading: pd.DataFrame | None = None,
    title: str | None = None,
    ax: Any | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot divergence over time with multiple horizons and statistical bands.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to plot
    horizons : list[int], optional
        Horizons to overlay (e.g., [1, 2, 3] for M+1, M+2, M+3).
        If None, plots all available horizons up to 6.
    show_bands : bool, default True
        Show rolling confidence bands (±1σ, ±2σ)
    band_window : int, default 252
        Rolling window for band calculation (trading days)
    band_levels : list[float], optional
        Standard deviation levels for bands. Default [1, 2].
    threshold_lines : list[float], optional
        Horizontal lines for signal trigger thresholds
    show_settlements : bool, default True
        Mark settlement dates for completed cohorts
    regime_shading : DataFrame, optional
        DataFrame with 'start', 'end', 'label' columns for regime shading
    title : str, optional
        Plot title. Auto-generated if not provided.
    ax : matplotlib.Axes, optional
        Existing axes to plot on (matplotlib only)
    figsize : tuple[float, float], optional
        Figure size if creating new figure
    backend : str, optional
        "matplotlib" or "plotly". Uses default if not specified.

    Returns
    -------
    Figure
        matplotlib Figure or plotly Figure depending on backend

    Examples
    --------
    >>> fig = plot_divergence_timeseries(panel)
    >>> fig = plot_divergence_timeseries(
    ...     panel,
    ...     horizons=[1, 2, 3],
    ...     show_bands=True,
    ...     threshold_lines=[2.0, -2.0]
    ... )
    """
    backend = check_backend(backend)
    config = get_config()

    if band_levels is None:
        band_levels = [1, 2]

    # Get data
    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    # Determine horizons to plot
    available_horizons = sorted(df["relative_horizon"].unique())
    if horizons is None:
        horizons = [h for h in available_horizons if h <= 6]
    else:
        horizons = [h for h in horizons if h in available_horizons]

    if not horizons:
        raise ValueError("No matching horizons found in panel")

    if title is None:
        title = "Divergence Time Series"

    if backend == "matplotlib":
        return _plot_timeseries_matplotlib(
            df=df,
            horizons=horizons,
            show_bands=show_bands,
            band_window=band_window,
            band_levels=band_levels,
            threshold_lines=threshold_lines,
            show_settlements=show_settlements,
            regime_shading=regime_shading,
            title=title,
            ax=ax,
            figsize=figsize,
            config=config,
        )
    else:
        return _plot_timeseries_plotly(
            df=df,
            horizons=horizons,
            show_bands=show_bands,
            band_window=band_window,
            band_levels=band_levels,
            threshold_lines=threshold_lines,
            show_settlements=show_settlements,
            regime_shading=regime_shading,
            title=title,
            figsize=figsize,
            config=config,
        )


def _plot_timeseries_matplotlib(
    df: pd.DataFrame,
    horizons: list[int],
    show_bands: bool,
    band_window: int,
    band_levels: list[float],
    threshold_lines: list[float] | None,
    show_settlements: bool,
    regime_shading: pd.DataFrame | None,
    title: str,
    ax: Any | None,
    figsize: tuple[float, float] | None,
    config: Any,
) -> PlotFigure:
    """Matplotlib implementation of timeseries plot."""
    import matplotlib.pyplot as plt

    # Create figure if needed
    if ax is None:
        fig, ax = create_figure(figsize=figsize, backend="matplotlib")
    else:
        fig = ax.get_figure()

    # Add regime shading first (background)
    if regime_shading is not None:
        for _, row in regime_shading.iterrows():
            ax.axvspan(
                row["start"],
                row["end"],
                alpha=0.1,
                color="gray",
                label=row.get("label", ""),
            )

    # Plot each horizon
    for h in horizons:
        h_data = df[df["relative_horizon"] == h].copy()
        h_data = h_data.sort_values("observation_date")

        color = get_horizon_color(h)
        ax.plot(
            h_data["observation_date"],
            h_data["divergence"],
            label=f"M+{h}",
            color=color,
            linewidth=config.line_width,
        )

        # Add bands for first horizon only (to avoid clutter)
        if show_bands and h == horizons[0] and len(h_data) >= band_window:
            rolling = h_data.set_index("observation_date")["divergence"].rolling(
                window=band_window, min_periods=band_window // 2
            )
            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            for level in sorted(band_levels, reverse=True):
                upper = rolling_mean + level * rolling_std
                lower = rolling_mean - level * rolling_std
                alpha = 0.1 if level == 2 else 0.2
                ax.fill_between(
                    upper.index,
                    lower.values,
                    upper.values,
                    alpha=alpha,
                    color=color,
                    label=f"±{level}σ" if h == horizons[0] else None,
                )

    # Add threshold lines
    if threshold_lines:
        for thresh in threshold_lines:
            ax.axhline(
                y=thresh,
                color="red",
                linestyle="--",
                linewidth=1,
                alpha=0.7,
                label=f"Threshold: {thresh}" if thresh == threshold_lines[0] else None,
            )

    # Add zero line
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Mark settlements
    if show_settlements and "settlement_value" in df.columns:
        settled = df[df["settlement_value"].notna()]
        if len(settled) > 0:
            # Get settlement dates (one per target_period)
            settlement_dates = (
                settled.groupby("target_period")["observation_date"].max().values
            )
            for date in settlement_dates:
                ax.axvline(x=date, color="green", linestyle=":", alpha=0.3)

    # Formatting
    ax.set_xlabel("Date")
    ax.set_ylabel("Divergence")
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.9)

    # Reduce gridline frequency: show annual (or quarterly) x-gridlines only
    import matplotlib.dates as _mdates

    ax.xaxis.set_major_locator(_mdates.YearLocator())
    ax.xaxis.set_minor_locator(_mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.grid(True, which="major", alpha=config.grid_alpha)
    ax.grid(True, which="minor", alpha=config.grid_alpha * 0.4, linestyle=":")

    plt.tight_layout()
    return fig


def _plot_timeseries_plotly(
    df: pd.DataFrame,
    horizons: list[int],
    show_bands: bool,
    band_window: int,
    band_levels: list[float],
    threshold_lines: list[float] | None,
    show_settlements: bool,
    regime_shading: pd.DataFrame | None,
    title: str,
    figsize: tuple[float, float] | None,
    config: Any,
) -> PlotFigure:
    """Plotly implementation of timeseries plot."""
    import plotly.graph_objects as go

    fig = go.Figure()

    if figsize is None:
        figsize = config.default_figsize
    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    # Add regime shading
    if regime_shading is not None:
        for _, row in regime_shading.iterrows():
            fig.add_vrect(
                x0=row["start"],
                x1=row["end"],
                fillcolor="gray",
                opacity=0.1,
                layer="below",
                line_width=0,
            )

    # Plot each horizon
    for h in horizons:
        h_data = df[df["relative_horizon"] == h].copy()
        h_data = h_data.sort_values("observation_date")

        color = get_horizon_color(h)

        fig.add_trace(
            go.Scatter(
                x=h_data["observation_date"],
                y=h_data["divergence"],
                name=f"M+{h}",
                mode="lines",
                line={"color": color, "width": 2},
                hovertemplate=(
                    "<b>Date</b>: %{x|%Y-%m-%d}<br>"
                    "<b>Divergence</b>: $%{y:.2f}<br>"
                    f"<b>Horizon</b>: M+{h}<br>"
                    "<extra></extra>"
                ),
            )
        )

        # Add bands for first horizon
        if show_bands and h == horizons[0] and len(h_data) >= band_window:
            rolling = h_data.set_index("observation_date")["divergence"].rolling(
                window=band_window, min_periods=band_window // 2
            )
            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            for level in sorted(band_levels, reverse=True):
                upper = rolling_mean + level * rolling_std
                lower = rolling_mean - level * rolling_std

                fig.add_trace(
                    go.Scatter(
                        x=upper.index,
                        y=upper.values,
                        mode="lines",
                        line={"width": 0},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=lower.index,
                        y=lower.values,
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor=f"rgba(100, 100, 100, {0.1 if level == 2 else 0.2})",
                        name=f"±{level}σ",
                        hoverinfo="skip",
                    )
                )

    # Add threshold lines
    if threshold_lines:
        for thresh in threshold_lines:
            fig.add_hline(
                y=thresh,
                line_dash="dash",
                line_color="red",
                opacity=0.7,
                annotation_text=f"Threshold: {thresh}",
            )

    # Add zero line
    fig.add_hline(y=0, line_color="black", line_width=0.5, opacity=0.5)

    # Layout
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Divergence",
        width=width,
        height=height,
        hovermode="x unified",
        legend={"yanchor": "top", "y": 0.99, "xanchor": "right", "x": 0.99},
    )

    return fig


def plot_divergence_by_target(
    panel: DivergencePanel,
    *,
    targets: list[str] | None = None,
    n_recent: int = 6,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot divergence time series faceted by target period.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to plot
    targets : list[str], optional
        Target periods to plot. If None, uses n_recent most recent.
    n_recent : int, default 6
        Number of most recent targets to plot if targets not specified
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        Plotting backend

    Returns
    -------
    Figure
        Multi-panel figure with one subplot per target
    """
    backend = check_backend(backend)
    config = get_config()

    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    # Determine targets
    all_targets = sorted(df["target_period"].unique())
    if targets is None:
        targets = all_targets[-n_recent:]
    else:
        targets = [t for t in targets if t in all_targets]

    if not targets:
        raise ValueError("No matching targets found")

    n_targets = len(targets)
    ncols = min(3, n_targets)
    nrows = (n_targets + ncols - 1) // ncols

    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)

    if title is None:
        title = "Divergence by Target Period"

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        axes = axes.flatten()

        for i, target in enumerate(targets):
            ax = axes[i]
            target_data = df[df["target_period"] == target].sort_values(
                "observation_date"
            )

            ax.plot(
                target_data["observation_date"],
                target_data["divergence"],
                color=get_horizon_color(2),
                linewidth=config.line_width,
            )
            ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)
            ax.set_title(f"Target: {target}")
            ax.set_xlabel("Date")
            ax.set_ylabel("Divergence")
            ax.grid(True, alpha=config.grid_alpha)

        # Hide empty subplots
        for i in range(len(targets), len(axes)):
            axes[i].set_visible(False)

        fig.suptitle(title, fontsize=config.title_fontsize)
        plt.tight_layout()
        return fig

    else:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=[f"Target: {t}" for t in targets],
        )

        for i, target in enumerate(targets):
            row = i // ncols + 1
            col = i % ncols + 1

            target_data = df[df["target_period"] == target].sort_values(
                "observation_date"
            )

            fig.add_trace(
                go.Scatter(
                    x=target_data["observation_date"],
                    y=target_data["divergence"],
                    mode="lines",
                    name=target,
                    showlegend=False,
                ),
                row=row,
                col=col,
            )

        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig.update_layout(title=title, width=width, height=height)

        return fig
