"""Distribution visualization for divergence data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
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


def plot_divergence_distribution(
    panel: DivergencePanel,
    *,
    by_horizon: bool = False,
    horizons: list[int] | None = None,
    show_kde: bool = True,
    show_qqplot: bool = False,
    current_value: float | None = None,
    bins: int | str = "auto",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot divergence distribution with optional horizon faceting.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to analyze
    by_horizon : bool, default False
        Create faceted histograms by horizon
    horizons : list[int], optional
        Specific horizons to include (if by_horizon=True)
    show_kde : bool, default True
        Overlay kernel density estimate
    show_qqplot : bool, default False
        Include Q-Q plot for normality assessment (creates subplot)
    current_value : float, optional
        Mark current divergence value with percentile annotation
    bins : int or str, default "auto"
        Number of bins or binning strategy
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        "matplotlib" or "plotly"

    Returns
    -------
    Figure
        Distribution plot(s)

    Examples
    --------
    >>> fig = plot_divergence_distribution(panel)
    >>> fig = plot_divergence_distribution(
    ...     panel,
    ...     by_horizon=True,
    ...     horizons=[1, 2, 3, 4],
    ...     current_value=4.0,
    ...     show_qqplot=True
    ... )
    """
    backend = check_backend(backend)
    config = get_config()

    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    if title is None:
        title = "Divergence Distribution"

    if by_horizon:
        return _plot_distribution_by_horizon(
            df=df,
            horizons=horizons,
            show_kde=show_kde,
            current_value=current_value,
            bins=bins,
            title=title,
            figsize=figsize,
            backend=backend,
            config=config,
        )
    else:
        return _plot_single_distribution(
            df=df,
            show_kde=show_kde,
            show_qqplot=show_qqplot,
            current_value=current_value,
            bins=bins,
            title=title,
            figsize=figsize,
            backend=backend,
            config=config,
        )


def _plot_single_distribution(
    df: pd.DataFrame,
    show_kde: bool,
    show_qqplot: bool,
    current_value: float | None,
    bins: int | str,
    title: str,
    figsize: tuple[float, float] | None,
    backend: str,
    config: Any,
) -> PlotFigure:
    """Plot single distribution across all data."""
    divergence = df["divergence"].dropna()

    if figsize is None:
        figsize = (10, 6) if not show_qqplot else (12, 5)

    if backend == "matplotlib":
        import matplotlib.pyplot as plt
        from scipy import stats

        if show_qqplot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        else:
            fig, ax1 = create_figure(figsize=figsize, backend="matplotlib")

        # Histogram
        ax1.hist(
            divergence,
            bins=bins,
            density=True,
            alpha=0.7,
            color=get_horizon_color(3),
            edgecolor="white",
            label="Histogram",
        )

        # KDE
        if show_kde and len(divergence) > 10:
            kde_x = np.linspace(divergence.min(), divergence.max(), 200)
            kde = stats.gaussian_kde(divergence)
            ax1.plot(kde_x, kde(kde_x), color="darkblue", linewidth=2, label="KDE")

        # Mark current value
        if current_value is not None:
            percentile = (divergence < current_value).mean() * 100
            ax1.axvline(
                x=current_value,
                color="red",
                linestyle="--",
                linewidth=2,
                label=f"Current: {current_value:.2f} ({percentile:.0f}th pctl)",
            )

        # Zero divergence reference line (labelled)
        ax1.axvline(
            x=0,
            color="black",
            linestyle="-",
            linewidth=1,
            alpha=0.7,
            label="Zero divergence",
        )

        # Stats text box: mean, std, skew
        stats_text = (
            f"μ = {divergence.mean():.2f}\n"
            f"σ = {divergence.std():.2f}\n"
            f"skew = {divergence.skew():.2f}"
        )
        ax1.text(
            0.98,
            0.95,
            stats_text,
            transform=ax1.transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
            fontsize=9,
        )

        ax1.set_xlabel("Divergence")
        ax1.set_ylabel("Density")
        ax1.set_title(title)
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=config.grid_alpha)

        # Q-Q plot
        if show_qqplot:
            stats.probplot(divergence, dist="norm", plot=ax2)
            ax2.set_title("Q-Q Plot (Normal)")
            ax2.grid(True, alpha=config.grid_alpha)

        plt.tight_layout()
        return fig

    else:  # plotly
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        if figsize is None:
            figsize = config.default_figsize
        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        if show_qqplot:
            fig = make_subplots(rows=1, cols=2, subplot_titles=[title, "Q-Q Plot"])
        else:
            fig = go.Figure()

        # Histogram
        fig.add_trace(
            go.Histogram(
                x=divergence,
                nbinsx=30 if bins == "auto" else bins,
                histnorm="probability density",
                name="Histogram",
                marker_color=get_horizon_color(3),
                opacity=0.7,
            ),
            row=1 if show_qqplot else None,
            col=1 if show_qqplot else None,
        )

        # Mark current value
        if current_value is not None:
            percentile = (divergence < current_value).mean() * 100
            fig.add_vline(
                x=current_value,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Current: {current_value:.2f} ({percentile:.0f}th pctl)",
            )

        # Zero line
        fig.add_vline(x=0, line_color="black", line_width=0.5, opacity=0.5)

        if show_qqplot:
            # Q-Q plot approximation
            from scipy import stats

            sorted_data = np.sort(divergence)
            theoretical_q = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_data)))
            fig.add_trace(
                go.Scatter(
                    x=theoretical_q,
                    y=sorted_data,
                    mode="markers",
                    name="Q-Q",
                    marker={"size": 4},
                ),
                row=1,
                col=2,
            )
            # Reference line
            fig.add_trace(
                go.Scatter(
                    x=[theoretical_q.min(), theoretical_q.max()],
                    y=[sorted_data.min(), sorted_data.max()],
                    mode="lines",
                    line={"color": "red", "dash": "dash"},
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

        fig.update_layout(
            title=title if not show_qqplot else None,
            xaxis_title="Divergence",
            yaxis_title="Density",
            width=width,
            height=height,
        )

        return fig


def _plot_distribution_by_horizon(
    df: pd.DataFrame,
    horizons: list[int] | None,
    show_kde: bool,
    current_value: float | None,
    bins: int | str,
    title: str,
    figsize: tuple[float, float] | None,
    backend: str,
    config: Any,
) -> PlotFigure:
    """Plot faceted distribution by horizon."""
    available_horizons = sorted(df["relative_horizon"].unique())

    if horizons is None:
        horizons = [h for h in available_horizons if h <= 6]
    else:
        horizons = [h for h in horizons if h in available_horizons]

    if not horizons:
        raise ValueError("No matching horizons found")

    n_horizons = len(horizons)
    ncols = min(3, n_horizons)
    nrows = (n_horizons + ncols - 1) // ncols

    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)

    if backend == "matplotlib":
        import matplotlib.pyplot as plt
        from scipy import stats

        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        axes = axes.flatten()

        for i, h in enumerate(horizons):
            ax = axes[i]
            h_data = df[df["relative_horizon"] == h]["divergence"].dropna()

            color = get_horizon_color(h)

            ax.hist(
                h_data,
                bins=bins,
                density=True,
                alpha=0.7,
                color=color,
                edgecolor="white",
            )

            if show_kde and len(h_data) > 10:
                kde_x = np.linspace(h_data.min(), h_data.max(), 100)
                kde = stats.gaussian_kde(h_data)
                ax.plot(kde_x, kde(kde_x), color="darkblue", linewidth=1.5)

            if current_value is not None:
                ax.axvline(x=current_value, color="red", linestyle="--", linewidth=1.5)

            ax.axvline(x=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)
            ax.set_title(f"M+{h}")
            ax.set_xlabel("Divergence")
            ax.set_ylabel("Density")
            ax.grid(True, alpha=config.grid_alpha)

        # Hide empty subplots
        for i in range(len(horizons), len(axes)):
            axes[i].set_visible(False)

        fig.suptitle(title, fontsize=config.title_fontsize)
        plt.tight_layout()
        return fig

    else:  # plotly
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=[f"M+{h}" for h in horizons],
        )

        for i, h in enumerate(horizons):
            row = i // ncols + 1
            col = i % ncols + 1

            h_data = df[df["relative_horizon"] == h]["divergence"].dropna()
            color = get_horizon_color(h)

            fig.add_trace(
                go.Histogram(
                    x=h_data,
                    nbinsx=20 if bins == "auto" else bins,
                    histnorm="probability density",
                    name=f"M+{h}",
                    marker_color=color,
                    opacity=0.7,
                    showlegend=False,
                ),
                row=row,
                col=col,
            )

        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig.update_layout(title=title, width=width, height=height)

        return fig


def plot_divergence_boxplot(
    panel: DivergencePanel,
    *,
    by: str = "relative_horizon",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot divergence boxplot by horizon or target period.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to analyze
    by : str, default "relative_horizon"
        Variable to group by ("relative_horizon" or "target_period")
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        Plotting backend

    Returns
    -------
    Figure
        Boxplot visualization
    """
    backend = check_backend(backend)
    config = get_config()

    df = panel.to_dataframe()

    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    if figsize is None:
        figsize = (10, 6)

    if title is None:
        title = f"Divergence Distribution by {by.replace('_', ' ').title()}"

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, ax = create_figure(figsize=figsize, backend="matplotlib")

        groups = sorted(df[by].unique())
        data = [df[df[by] == g]["divergence"].dropna().values for g in groups]

        bp = ax.boxplot(data, patch_artist=True)

        # Color by horizon if applicable
        if by == "relative_horizon":
            for _i, (box, group) in enumerate(zip(bp["boxes"], groups, strict=False)):
                box.set_facecolor(get_horizon_color(int(group)))
                box.set_alpha(0.7)
            labels = [f"M+{int(g)}" for g in groups]
        else:
            labels = [str(g) for g in groups]

        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)
        ax.set_xlabel(by.replace("_", " ").title())
        ax.set_ylabel("Divergence")
        ax.set_title(title)
        ax.grid(True, alpha=config.grid_alpha, axis="y")

        plt.tight_layout()
        return fig

    else:
        import plotly.graph_objects as go

        groups = sorted(df[by].unique())

        fig = go.Figure()

        for g in groups:
            g_data = df[df[by] == g]["divergence"].dropna()
            label = f"M+{int(g)}" if by == "relative_horizon" else str(g)
            color = get_horizon_color(int(g)) if by == "relative_horizon" else None

            fig.add_trace(
                go.Box(
                    y=g_data,
                    name=label,
                    marker_color=color,
                    boxmean=True,
                )
            )

        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig.add_hline(y=0, line_color="black", line_width=0.5, opacity=0.5)

        fig.update_layout(
            title=title,
            xaxis_title=by.replace("_", " ").title(),
            yaxis_title="Divergence",
            width=width,
            height=height,
        )

        return fig


def plot_seasonal_divergence(
    panel: DivergencePanel,
    *,
    freq: str = "month",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot mean divergence by calendar period with standard deviation bands.

    Uses :meth:`DivergencePanel.seasonal_metrics` to compute the per-period
    statistics and renders a bar chart with error bars showing +/- 1 standard
    deviation.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to visualize.
    freq : str
        Aggregation frequency: ``'month'``, ``'quarter'``, or ``'season'``.
    title : str, optional
        Custom plot title.
    figsize : tuple[float, float], optional
        Figure size in inches.
    backend : str, optional
        ``'matplotlib'`` or ``'plotly'``.

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure.

    Raises
    ------
    ValueError
        If the panel is empty.

    Examples
    --------
    >>> fig = plot_seasonal_divergence(panel, freq="month")
    >>> fig = plot_seasonal_divergence(panel, freq="quarter", backend="plotly")
    """
    backend = check_backend(backend)
    config = get_config()

    df = panel.to_dataframe()
    if len(df) == 0:
        raise ValueError("Cannot plot empty panel")

    metrics = panel.seasonal_metrics(freq=freq)

    # Build human-readable x-axis labels
    _month_names = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    if freq == "month":
        labels = [_month_names[int(m) - 1] for m in metrics["period"]]
    elif freq == "quarter":
        labels = [f"Q{int(q)}" for q in metrics["period"]]
    else:  # season
        labels = [str(s) for s in metrics["period"]]

    freq_label = freq.capitalize()
    if title is None:
        title = f"Divergence Seasonality by {freq_label}"

    if figsize is None:
        figsize = (10, 6)

    means = metrics["mean"].values
    stds = metrics["std"].fillna(0).values

    if backend == "matplotlib":
        return _seasonal_matplotlib(
            labels=labels,
            means=means,
            stds=stds,
            title=title,
            figsize=figsize,
            config=config,
        )
    else:
        return _seasonal_plotly(
            labels=labels,
            means=means,
            stds=stds,
            title=title,
            figsize=figsize,
        )


def _seasonal_matplotlib(
    labels: list[str],
    means: np.ndarray,
    stds: np.ndarray,
    title: str,
    figsize: tuple[float, float],
    config: Any,
) -> PlotFigure:
    """Render seasonal divergence bar chart with matplotlib."""
    import matplotlib.pyplot as plt

    fig, ax = create_figure(figsize=figsize, backend="matplotlib")

    x = np.arange(len(labels))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=4,
        color="steelblue",
        alpha=0.75,
        edgecolor="white",
        error_kw={"elinewidth": 1.2, "capthick": 1.2},
    )

    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Period")
    ax.set_ylabel("Mean Divergence")
    ax.set_title(title)
    ax.grid(True, alpha=config.grid_alpha, axis="y")

    plt.tight_layout()
    return fig


def _seasonal_plotly(
    labels: list[str],
    means: np.ndarray,
    stds: np.ndarray,
    title: str,
    figsize: tuple[float, float],
) -> PlotFigure:
    """Render seasonal divergence bar chart with plotly."""
    import plotly.graph_objects as go

    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=labels,
            y=means,
            error_y={"type": "data", "array": stds, "visible": True},
            marker_color="steelblue",
            opacity=0.75,
            name="Mean Divergence",
        )
    )

    fig.add_hline(y=0, line_color="black", line_width=0.8, opacity=0.7)

    fig.update_layout(
        title=title,
        xaxis_title="Period",
        yaxis_title="Mean Divergence",
        width=width,
        height=height,
    )

    return fig
