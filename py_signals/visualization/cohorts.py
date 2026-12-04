"""Cohort visualization for convergence path analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.visualization.config import (
    OUTCOME_COLORS,
    PlotFigure,
    check_backend,
    create_figure,
    get_config,
    get_horizon_color,
)

if TYPE_CHECKING:
    from py_signals.analysis.convergence import ConvergenceAnalysis
    from py_signals.core.cohort import Cohort, CohortCollection


def plot_cohort_paths(
    cohorts: CohortCollection,
    *,
    n_recent: int = 10,
    highlight: str | list[str] | None = None,
    color_by: str = "outcome",
    outcome_threshold: float = 0.5,
    show_mean: bool = True,
    alpha: float = 0.3,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Overlay convergence paths for multiple cohorts (spaghetti plot).

    Parameters
    ----------
    cohorts : CohortCollection
        Collection of cohorts to plot
    n_recent : int, default 10
        Number of most recent complete cohorts to show
    highlight : str or list[str], optional
        Target period(s) to highlight (e.g., "2025-03")
    color_by : str, default "outcome"
        How to color paths:
        - "outcome": green if converged, red if diverged at settlement
        - "magnitude": color by initial divergence magnitude
        - "direction": color by divergence direction (positive/negative)
        - "uniform": all same color
    outcome_threshold : float, default 0.5
        Threshold for "converged" classification (absolute divergence at settlement)
    show_mean : bool, default True
        Show mean path across all cohorts
    alpha : float, default 0.3
        Transparency for individual paths
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        "matplotlib" or "plotly"

    Returns
    -------
    Figure
        Spaghetti plot visualization

    Examples
    --------
    >>> fig = plot_cohort_paths(cohorts, n_recent=15, color_by="outcome")
    >>> fig = plot_cohort_paths(cohorts, highlight="2025-03", show_mean=True)
    """
    backend = check_backend(backend)
    config = get_config()

    if figsize is None:
        figsize = (10, 6)

    if title is None:
        title = "Cohort Convergence Paths"

    # Get complete cohorts sorted by target period
    complete = cohorts.filter_complete()
    if complete.n_cohorts == 0:
        raise ValueError("No complete cohorts available for plotting")

    # Sort by target period and take most recent
    sorted_cohorts = sorted(complete, key=lambda c: c.target_period, reverse=True)
    plot_cohorts = sorted_cohorts[:n_recent]

    import warnings as _warnings

    # Ensure highlight is a list
    if highlight is None:
        highlight = []
    elif isinstance(highlight, str):
        highlight = [highlight]

    # Warn about highlighted cohorts outside the plotted window
    if highlight:
        plot_periods = {c.target_period for c in plot_cohorts}
        for h_period in highlight:
            if h_period not in plot_periods:
                _warnings.warn(
                    f"Highlighted cohort '{h_period}' is not in the top-{n_recent} "
                    f"most recent cohorts — it will not appear in the plot.",
                    UserWarning,
                    stacklevel=2,
                )

    if backend == "matplotlib":
        return _plot_paths_matplotlib(
            cohorts=plot_cohorts,
            highlight=highlight,
            color_by=color_by,
            outcome_threshold=outcome_threshold,
            show_mean=show_mean,
            alpha=alpha,
            title=title,
            figsize=figsize,
            config=config,
        )
    else:
        return _plot_paths_plotly(
            cohorts=plot_cohorts,
            highlight=highlight,
            color_by=color_by,
            outcome_threshold=outcome_threshold,
            show_mean=show_mean,
            alpha=alpha,
            title=title,
            figsize=figsize,
            config=config,
        )


def _get_cohort_color(
    cohort: Cohort,
    color_by: str,
    outcome_threshold: float,
) -> str:
    """Determine color for a cohort based on coloring strategy."""
    if color_by == "uniform":
        return get_horizon_color(3)

    path = cohort.convergence_path
    if len(path) == 0:
        return OUTCOME_COLORS["neutral"]

    if color_by == "outcome":
        # Color by whether cohort converged
        final_div = abs(path.iloc[-1]["divergence"])
        if final_div <= outcome_threshold:
            return OUTCOME_COLORS["converged"]
        else:
            return OUTCOME_COLORS["diverged"]

    elif color_by == "direction":
        # Color by initial divergence direction
        initial_div = path.iloc[0]["divergence"]
        if initial_div > 0:
            return "#3498db"  # Blue for positive (long)
        else:
            return "#e74c3c"  # Red for negative (short)

    elif color_by == "magnitude":
        # Use a gradient based on initial magnitude
        initial_div = abs(path.iloc[0]["divergence"])
        # Normalize to 0-1 range (assuming typical range of 0-10)
        intensity = min(1.0, initial_div / 10.0)
        # Interpolate between light and dark
        r = int(100 + 155 * (1 - intensity))
        g = int(100 + 155 * (1 - intensity))
        b = int(200 - 100 * intensity)
        return f"#{r:02x}{g:02x}{b:02x}"

    return OUTCOME_COLORS["neutral"]


def _plot_paths_matplotlib(
    cohorts: list,
    highlight: list[str],
    color_by: str,
    outcome_threshold: float,
    show_mean: bool,
    alpha: float,
    title: str,
    figsize: tuple[float, float],
    config: Any,
) -> PlotFigure:
    """Matplotlib implementation of spaghetti plot."""
    import matplotlib.pyplot as plt

    fig, ax = create_figure(figsize=figsize, backend="matplotlib")

    # Collect data for mean calculation
    all_horizons = set()
    horizon_values: dict[int, list[float]] = {}

    for cohort in cohorts:
        path = cohort.convergence_path
        if len(path) == 0:
            continue

        horizons = path["relative_horizon"].values
        divergences = path["divergence"].values

        # Determine styling
        is_highlighted = cohort.target_period in highlight
        color = _get_cohort_color(cohort, color_by, outcome_threshold)
        line_alpha = 0.9 if is_highlighted else alpha
        line_width = 2.5 if is_highlighted else 1.0
        zorder = 10 if is_highlighted else 1

        ax.plot(
            horizons,
            divergences,
            color=color,
            alpha=line_alpha,
            linewidth=line_width,
            zorder=zorder,
            label=cohort.target_period if is_highlighted else None,
        )

        # Collect for mean
        for h, d in zip(horizons, divergences, strict=False):
            all_horizons.add(h)
            if h not in horizon_values:
                horizon_values[h] = []
            horizon_values[h].append(d)

    # Plot mean path
    if show_mean and horizon_values:
        mean_horizons = sorted(horizon_values.keys())
        mean_divergences = [np.mean(horizon_values[h]) for h in mean_horizons]
        ax.plot(
            mean_horizons,
            mean_divergences,
            color="black",
            linewidth=2.5,
            linestyle="--",
            label="Mean",
            zorder=5,
        )

    # Zero line
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Formatting
    ax.set_xlabel("Horizon (M+n)  ←  Approaching settlement")
    ax.set_ylabel("Divergence")
    ax.set_title(title)

    # Invert x-axis so settlement is on the right (M+6 far left, M+1 near right)
    ax.invert_xaxis()

    # Set x-ticks
    if all_horizons:
        ax.set_xticks(sorted(all_horizons))
        ax.set_xticklabels([f"M+{h}" for h in sorted(all_horizons)])

    # Add directional annotation so axis convention is unambiguous
    ax.annotate(
        "Left = earliest (M+6)  |  Right = nearest settlement (M+1)",
        xy=(0.5, -0.12),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    # Legend only if there are highlighted items or mean
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper left")

    ax.grid(True, alpha=config.grid_alpha)

    plt.tight_layout()
    return fig


def _plot_paths_plotly(
    cohorts: list,
    highlight: list[str],
    color_by: str,
    outcome_threshold: float,
    show_mean: bool,
    alpha: float,
    title: str,
    figsize: tuple[float, float],
    config: Any,
) -> PlotFigure:
    """Plotly implementation of spaghetti plot."""
    import plotly.graph_objects as go

    fig = go.Figure()

    horizon_values: dict[int, list[float]] = {}

    for cohort in cohorts:
        path = cohort.convergence_path
        if len(path) == 0:
            continue

        horizons = path["relative_horizon"].values
        divergences = path["divergence"].values

        is_highlighted = cohort.target_period in highlight
        color = _get_cohort_color(cohort, color_by, outcome_threshold)
        line_width = 3 if is_highlighted else 1

        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=divergences,
                mode="lines",
                name=cohort.target_period if is_highlighted else None,
                showlegend=is_highlighted,
                line={
                    "color": color,
                    "width": line_width,
                },
                opacity=0.9 if is_highlighted else alpha,
                hovertemplate=(
                    f"<b>{cohort.target_period}</b><br>"
                    "Horizon: M+%{x}<br>"
                    "Divergence: %{y:.2f}<br>"
                    "<extra></extra>"
                ),
            )
        )

        # Collect for mean
        for h, d in zip(horizons, divergences, strict=False):
            if h not in horizon_values:
                horizon_values[h] = []
            horizon_values[h].append(d)

    # Plot mean path
    if show_mean and horizon_values:
        mean_horizons = sorted(horizon_values.keys())
        mean_divergences = [np.mean(horizon_values[h]) for h in mean_horizons]
        fig.add_trace(
            go.Scatter(
                x=mean_horizons,
                y=mean_divergences,
                mode="lines",
                name="Mean",
                line={"color": "black", "width": 3, "dash": "dash"},
            )
        )

    # Zero line
    fig.add_hline(y=0, line_color="black", line_width=0.5, opacity=0.5)

    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig.update_layout(
        title=title,
        xaxis_title="Horizon",
        yaxis_title="Divergence",
        width=width,
        height=height,
        xaxis={
            "autorange": "reversed",  # Settlement on right
            "tickmode": "array",
            "tickvals": sorted(horizon_values.keys()) if horizon_values else [],
            "ticktext": (
                [f"M+{h}" for h in sorted(horizon_values.keys())]
                if horizon_values
                else []
            ),
        },
    )

    return fig


def plot_funnel(
    analysis: ConvergenceAnalysis,
    *,
    cohorts: CohortCollection | None = None,
    percentile_bands: list[tuple[float, float]] | None = None,
    show_mean: bool = True,
    show_median: bool = True,
    current_cohort: Cohort | None = None,
    highlight_path: bool = True,
    show_density: bool = False,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Fan chart showing divergence distribution by horizon with convergence pattern.

    X-axis: Horizon (M+6 -> M+1 -> Settlement)
    Y-axis: Divergence
    Bands: Confidence intervals at specified percentile levels

    Parameters
    ----------
    analysis : ConvergenceAnalysis
        Result from analyze_convergence()
    percentile_bands : list[tuple], optional
        Percentile pairs for confidence bands. Default [(5, 95), (25, 75)].
    show_mean : bool, default True
        Show mean path line
    show_median : bool, default True
        Show median path line
    current_cohort : Cohort, optional
        Highlight current cohort's path on the funnel
    highlight_path : bool, default True
        If current_cohort provided, highlight its path
    show_density : bool, default False
        Show historical path density shading using 2D histogram of cohort paths
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        "matplotlib" or "plotly"

    Returns
    -------
    Figure
        Funnel/fan chart visualization

    Examples
    --------
    >>> convergence = cohorts.analyze_convergence()
    >>> fig = plot_funnel(convergence)
    >>> fig = plot_funnel(
    ...     convergence,
    ...     current_cohort=panel.get_cohort("2025-03"),
    ...     percentile_bands=[(5, 95), (25, 75)],
    ...     show_density=True,
    ... )
    """
    import warnings as _warnings

    backend = check_backend(backend)
    config = get_config()

    if percentile_bands is None:
        percentile_bands = [(5, 95), (25, 75)]

    if figsize is None:
        figsize = (10, 6)

    if title is None:
        title = f"Convergence Funnel (n={analysis.n_cohorts} cohorts)"

    # Get metrics dataframe
    df = analysis.to_dataframe()
    horizons = sorted(df["horizon"].values, reverse=True)  # High to low

    # Build empirical band values per horizon if cohorts provided
    # Always include 50.0 (median) so show_median can use it
    empirical_bands: dict[int, dict[float, float]] | None = None
    if cohorts is not None:
        empirical_bands = {}
        all_pcts = {pct for band in percentile_bands for pct in band} | {50.0}
        for h in horizons:
            vals = cohorts.get_horizon_values(h)
            if len(vals) >= 2:
                empirical_bands[h] = {
                    pct: float(np.percentile(vals, pct)) for pct in all_pcts
                }
    else:
        _warnings.warn(
            "Gaussian approximation used for funnel bands — pass cohorts= for empirical percentile bands.",
            UserWarning,
            stacklevel=2,
        )

    # Collect all individual cohort path observations for density rendering
    density_points: list[tuple[int, float]] = []
    if show_density and hasattr(analysis, "cohorts"):
        for cohort in analysis.cohorts:
            path = cohort.convergence_path
            for _, row in path.iterrows():
                density_points.append(
                    (int(row["relative_horizon"]), float(row["divergence"]))
                )

    if backend == "matplotlib":
        return _plot_funnel_matplotlib(
            df=df,
            horizons=horizons,
            percentile_bands=percentile_bands,
            empirical_bands=empirical_bands,
            show_mean=show_mean,
            show_median=show_median,
            current_cohort=current_cohort,
            highlight_path=highlight_path,
            show_density=show_density,
            density_points=density_points,
            title=title,
            figsize=figsize,
            config=config,
        )
    else:
        return _plot_funnel_plotly(
            df=df,
            horizons=horizons,
            percentile_bands=percentile_bands,
            empirical_bands=empirical_bands,
            show_mean=show_mean,
            show_median=show_median,
            current_cohort=current_cohort,
            highlight_path=highlight_path,
            show_density=show_density,
            density_points=density_points,
            title=title,
            figsize=figsize,
            config=config,
        )


def _plot_funnel_matplotlib(
    df: pd.DataFrame,
    horizons: list[int],
    percentile_bands: list[tuple[float, float]],
    empirical_bands: dict | None,
    show_mean: bool,
    show_median: bool,
    current_cohort: Any,
    highlight_path: bool,
    show_density: bool,
    density_points: list[tuple[int, float]],
    title: str,
    figsize: tuple[float, float],
    config: Any,
) -> PlotFigure:
    """Matplotlib implementation of funnel plot."""
    import matplotlib.pyplot as plt

    fig, ax = create_figure(figsize=figsize, backend="matplotlib")

    # Get mean and std for each horizon
    means = []
    stds = []
    for h in horizons:
        row = df[df["horizon"] == h]
        if len(row) > 0:
            means.append(row["mean_divergence"].values[0])
            stds.append(row["std_divergence"].values[0])
        else:
            means.append(np.nan)
            stds.append(np.nan)

    means = np.array(means)
    stds = np.array(stds)

    # Density shading: 2D histogram of all historical path observations
    if show_density and density_points:
        h_vals = np.array([p[0] for p in density_points], dtype=float)
        d_vals = np.array([p[1] for p in density_points], dtype=float)
        if len(h_vals) > 10:
            ax.hexbin(
                h_vals,
                d_vals,
                gridsize=min(20, len({int(v) for v in h_vals})),
                cmap="Blues",
                alpha=0.4,
                mincnt=1,
            )

    # Plot bands — empirical percentiles when available, Gaussian approximation otherwise
    sorted_bands = sorted(percentile_bands, key=lambda x: x[1] - x[0], reverse=True)

    for lower_pct, upper_pct in sorted_bands:
        if empirical_bands is not None:
            lower = np.array(
                [empirical_bands.get(h, {}).get(lower_pct, np.nan) for h in horizons]
            )
            upper = np.array(
                [empirical_bands.get(h, {}).get(upper_pct, np.nan) for h in horizons]
            )
            band_label = f"{lower_pct:.0f}-{upper_pct:.0f}th percentile"
        else:
            from scipy import stats as _scipy_stats

            lower_z = _scipy_stats.norm.ppf(lower_pct / 100)
            upper_z = _scipy_stats.norm.ppf(upper_pct / 100)
            lower = means + lower_z * stds
            upper = means + upper_z * stds
            band_label = f"±{upper_pct / 100:.2g}σ (approx)"

        alpha = 0.15 if (upper_pct - lower_pct) > 50 else 0.25
        ax.fill_between(
            horizons,
            lower,
            upper,
            alpha=alpha,
            color="#3498db",
            label=band_label,
        )

    # Plot mean
    if show_mean:
        ax.plot(
            horizons,
            means,
            color="#2c3e50",
            linewidth=2,
            label="Mean",
            marker="o",
            markersize=4,
        )

    # Plot median (approximated as mean when raw data unavailable)
    if show_median:
        ax.plot(
            horizons,
            means,
            color="#27ae60",
            linewidth=2,
            linestyle="--",
            label="Median (approx)",
        )

    # Highlight current cohort
    if current_cohort is not None and highlight_path:
        path = current_cohort.convergence_path
        if len(path) > 0:
            ax.plot(
                path["relative_horizon"].values,
                path["divergence"].values,
                color="#e74c3c",
                linewidth=3,
                marker="s",
                markersize=6,
                label=f"Current: {current_cohort.target_period}",
                zorder=10,
            )

    # Zero line
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

    # Formatting
    ax.set_xlabel("Horizon (M+n)  ←  Approaching settlement")
    ax.set_ylabel("Divergence")
    ax.set_title(title)

    # Invert x-axis so M+6 is on the left (far from settlement) and M+1 is on right (near)
    ax.invert_xaxis()
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"M+{h}" for h in horizons])

    # Add directional annotation so axis convention is unambiguous
    ax.annotate(
        "Left = earliest (M+6)  |  Right = nearest settlement (M+1)",
        xy=(0.5, -0.12),
        xycoords="axes fraction",
        ha="center",
        va="top",
        fontsize=8,
        color="#555555",
        style="italic",
    )

    ax.legend(loc="upper left")
    ax.grid(True, alpha=config.grid_alpha)

    plt.tight_layout()
    return fig


def _plot_funnel_plotly(
    df: pd.DataFrame,
    horizons: list[int],
    percentile_bands: list[tuple[float, float]],
    empirical_bands: dict | None,
    show_mean: bool,
    show_median: bool,
    current_cohort: Any,
    highlight_path: bool,
    show_density: bool,
    density_points: list[tuple[int, float]],
    title: str,
    figsize: tuple[float, float],
    config: Any,
) -> PlotFigure:
    """Plotly implementation of funnel plot."""
    import plotly.graph_objects as go

    fig = go.Figure()

    # Get mean and std for each horizon
    means = []
    stds = []
    for h in horizons:
        row = df[df["horizon"] == h]
        if len(row) > 0:
            means.append(row["mean_divergence"].values[0])
            stds.append(row["std_divergence"].values[0])
        else:
            means.append(np.nan)
            stds.append(np.nan)

    means = np.array(means)
    stds = np.array(stds)

    # Density shading: 2D histogram trace
    if show_density and density_points:
        h_vals = [p[0] for p in density_points]
        d_vals = [p[1] for p in density_points]
        if len(h_vals) > 10:
            fig.add_trace(
                go.Histogram2d(
                    x=h_vals,
                    y=d_vals,
                    colorscale="Blues",
                    opacity=0.4,
                    showscale=False,
                    name="Density",
                    hoverinfo="skip",
                )
            )

    # Plot bands — empirical percentiles when available, Gaussian approximation otherwise
    sorted_bands = sorted(percentile_bands, key=lambda x: x[1] - x[0], reverse=True)

    for lower_pct, upper_pct in sorted_bands:
        if empirical_bands is not None:
            lower = np.array(
                [empirical_bands.get(h, {}).get(lower_pct, np.nan) for h in horizons]
            )
            upper = np.array(
                [empirical_bands.get(h, {}).get(upper_pct, np.nan) for h in horizons]
            )
            band_label = f"{lower_pct:.0f}-{upper_pct:.0f}th pctl"
        else:
            from scipy import stats as _scipy_stats

            lower_z = _scipy_stats.norm.ppf(lower_pct / 100)
            upper_z = _scipy_stats.norm.ppf(upper_pct / 100)
            lower = means + lower_z * stds
            upper = means + upper_z * stds
            band_label = f"±{upper_pct / 100:.2g}σ (approx)"

        opacity = 0.15 if (upper_pct - lower_pct) > 50 else 0.25

        # Upper bound (invisible, for fill reference)
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=upper,
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        # Lower bound with fill
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=lower,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=f"rgba(52, 152, 219, {opacity})",
                name=band_label,
                hoverinfo="skip",
            )
        )

    # Plot mean
    if show_mean:
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=means,
                mode="lines+markers",
                name="Mean",
                line={"color": "#2c3e50", "width": 2},
                marker={"size": 6},
            )
        )

    # Plot median — empirical when available, else same as means with note
    if show_median:
        if empirical_bands is not None:
            medians = np.array(
                [empirical_bands.get(h, {}).get(50.0, np.nan) for h in horizons]
            )
            median_label = "Median"
        else:
            medians = means
            median_label = "Median (approx)"
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=medians,
                mode="lines+markers",
                name=median_label,
                line={"color": "#27ae60", "width": 2, "dash": "dash"},
                marker={"size": 5},
            )
        )

    # Highlight current cohort
    if current_cohort is not None and highlight_path:
        path = current_cohort.convergence_path
        if len(path) > 0:
            fig.add_trace(
                go.Scatter(
                    x=path["relative_horizon"].values,
                    y=path["divergence"].values,
                    mode="lines+markers",
                    name=f"Current: {current_cohort.target_period}",
                    line={"color": "#e74c3c", "width": 3},
                    marker={"size": 8, "symbol": "square"},
                )
            )

    # Zero line
    fig.add_hline(y=0, line_color="black", line_width=0.5, opacity=0.5)

    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig.update_layout(
        title=title,
        xaxis_title="Horizon",
        yaxis_title="Divergence",
        width=width,
        height=height,
        xaxis={
            "autorange": "reversed",
            "tickmode": "array",
            "tickvals": horizons,
            "ticktext": [f"M+{h}" for h in horizons],
        },
    )

    return fig


def plot_cohort_comparison(
    current_cohort: Cohort,
    historical: CohortCollection,
    *,
    percentile_bands: list[tuple[float, float]] | None = None,
    show_similar: int = 5,
    similarity_metric: str = "initial_divergence",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Compare current cohort path against historical distribution.

    Renders percentile bands from historical cohort data plus the most
    similar individual cohort paths.

    Parameters
    ----------
    current_cohort : Cohort
        The current (possibly incomplete) cohort
    historical : CohortCollection
        Historical cohorts for comparison
    percentile_bands : list[tuple], optional
        Percentile pairs for historical distribution bands. Default [(10, 90), (25, 75)].
    show_similar : int, default 5
        Number of most similar historical cohorts to show
    similarity_metric : str, default "initial_divergence"
        How to measure similarity:
        - "initial_divergence": similar starting divergence
        - "compression_rate": similar compression rate
    title : str, optional
        Plot title
    figsize : tuple[float, float], optional
        Figure size
    backend : str, optional
        "matplotlib" or "plotly"

    Returns
    -------
    Figure
        Comparison visualization
    """
    backend = check_backend(backend)
    config = get_config()

    if percentile_bands is None:
        percentile_bands = [(10, 90), (25, 75)]

    if figsize is None:
        figsize = (10, 6)

    if title is None:
        title = f"Cohort Comparison: {current_cohort.target_period}"

    # Get current cohort's initial divergence
    current_path = current_cohort.convergence_path
    if len(current_path) == 0:
        raise ValueError("Current cohort has no observations")

    current_initial = current_path.iloc[0]["divergence"]

    # Find similar historical cohorts
    complete_historical = historical.filter_complete()
    similarities = []

    for cohort in complete_historical:
        hist_path = cohort.convergence_path
        if len(hist_path) == 0:
            continue

        if similarity_metric == "initial_divergence":
            hist_initial = hist_path.iloc[0]["divergence"]
            similarity = abs(current_initial - hist_initial)
        elif similarity_metric == "compression_rate":
            try:
                current_rate = current_cohort.compression_rate()
                hist_rate = cohort.compression_rate()
                similarity = abs(current_rate - hist_rate)
            except Exception:
                continue
        else:
            continue

        similarities.append((cohort, similarity))

    # Sort by similarity (lower is more similar)
    similarities.sort(key=lambda x: x[1])
    similar_cohorts = [c for c, _ in similarities[:show_similar]]

    # Build per-horizon distribution from ALL complete historical cohorts for bands
    horizon_data: dict[int, list[float]] = {}
    for cohort in complete_historical:
        hist_path = cohort.convergence_path
        for _, row in hist_path.iterrows():
            h = int(row["relative_horizon"])
            d = float(row["divergence"])
            horizon_data.setdefault(h, []).append(d)

    band_horizons = sorted(horizon_data.keys(), reverse=True)

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, ax = create_figure(figsize=figsize, backend="matplotlib")

        # Render percentile bands from historical distribution
        if percentile_bands and band_horizons:
            sorted_pb = sorted(
                percentile_bands, key=lambda x: x[1] - x[0], reverse=True
            )
            for lower_pct, upper_pct in sorted_pb:
                lower_vals = [
                    np.percentile(horizon_data[h], lower_pct) for h in band_horizons
                ]
                upper_vals = [
                    np.percentile(horizon_data[h], upper_pct) for h in band_horizons
                ]
                band_alpha = 0.15 if (upper_pct - lower_pct) > 50 else 0.25
                ax.fill_between(
                    band_horizons,
                    lower_vals,
                    upper_vals,
                    alpha=band_alpha,
                    color="#3498db",
                    label=f"{lower_pct}-{upper_pct}th pctl (hist)",
                )

        # Plot similar historical cohorts
        for cohort in similar_cohorts:
            path = cohort.convergence_path
            ax.plot(
                path["relative_horizon"].values,
                path["divergence"].values,
                color="#95a5a6",
                alpha=0.5,
                linewidth=1,
            )

        # Plot current cohort prominently
        ax.plot(
            current_path["relative_horizon"].values,
            current_path["divergence"].values,
            color="#e74c3c",
            linewidth=3,
            marker="o",
            markersize=8,
            label=f"Current: {current_cohort.target_period}",
            zorder=10,
        )

        # Zero line
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5, alpha=0.5)

        ax.set_xlabel("Horizon (M+n)  ←  Approaching settlement")
        ax.set_ylabel("Divergence")
        ax.set_title(title)
        ax.invert_xaxis()
        if band_horizons:
            ax.set_xticks(band_horizons)
            ax.set_xticklabels([f"M+{h}" for h in band_horizons])
        ax.annotate(
            "Left = earliest (M+6)  |  Right = nearest settlement (M+1)",
            xy=(0.5, -0.12),
            xycoords="axes fraction",
            ha="center",
            va="top",
            fontsize=8,
            color="#555555",
            style="italic",
        )
        ax.legend(loc="upper left")
        ax.grid(True, alpha=config.grid_alpha)

        plt.tight_layout()
        return fig

    else:
        import plotly.graph_objects as go

        fig = go.Figure()

        # Render percentile bands from historical distribution
        if percentile_bands and band_horizons:
            sorted_pb = sorted(
                percentile_bands, key=lambda x: x[1] - x[0], reverse=True
            )
            for lower_pct, upper_pct in sorted_pb:
                lower_vals = [
                    np.percentile(horizon_data[h], lower_pct) for h in band_horizons
                ]
                upper_vals = [
                    np.percentile(horizon_data[h], upper_pct) for h in band_horizons
                ]
                opacity = 0.15 if (upper_pct - lower_pct) > 50 else 0.25
                # Upper bound
                fig.add_trace(
                    go.Scatter(
                        x=band_horizons,
                        y=upper_vals,
                        mode="lines",
                        line={"width": 0},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # Lower bound with fill
                fig.add_trace(
                    go.Scatter(
                        x=band_horizons,
                        y=lower_vals,
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor=f"rgba(52, 152, 219, {opacity})",
                        name=f"{lower_pct}-{upper_pct}th pctl",
                        hoverinfo="skip",
                    )
                )

        # Plot similar historical
        for cohort in similar_cohorts:
            path = cohort.convergence_path
            fig.add_trace(
                go.Scatter(
                    x=path["relative_horizon"].values,
                    y=path["divergence"].values,
                    mode="lines",
                    name=cohort.target_period,
                    line={"color": "#95a5a6", "width": 1},
                    opacity=0.5,
                )
            )

        # Plot current
        fig.add_trace(
            go.Scatter(
                x=current_path["relative_horizon"].values,
                y=current_path["divergence"].values,
                mode="lines+markers",
                name=f"Current: {current_cohort.target_period}",
                line={"color": "#e74c3c", "width": 3},
                marker={"size": 10},
            )
        )

        fig.add_hline(y=0, line_color="black", line_width=0.5, opacity=0.5)

        width = int(figsize[0] * 80)
        height = int(figsize[1] * 80)

        fig.update_layout(
            title=title,
            xaxis_title="Horizon",
            yaxis_title="Divergence",
            width=width,
            height=height,
            xaxis={
                "autorange": "reversed",
                "tickmode": "array",
                "tickvals": band_horizons,
                "ticktext": [f"M+{h}" for h in band_horizons],
            },
        )

        return fig


_METRIC_LABELS: dict[str, str] = {
    "mean_convergence": "Mean Convergence (entry - settlement |div|)",
    "convergence_rate": "Convergence Rate (fraction below threshold)",
    "mean_compression_rate": "Mean Compression Rate",
    "mean_entry_divergence": "Mean Entry |Divergence|",
}


def plot_convergence_by_quantile(
    quantile_df: pd.DataFrame,
    metric: str = "mean_convergence",
    backend: str | None = None,
    figsize: tuple[int, int] = (10, 6),
    title: str | None = None,
) -> PlotFigure:
    """
    Plot convergence metrics by divergence magnitude quantile.

    Visualizes how convergence behavior varies across divergence magnitude buckets.
    Useful for understanding if large divergences converge faster/slower than small ones.

    Parameters
    ----------
    quantile_df : pd.DataFrame
        Output from convergence_by_quantile()
    metric : str, default "mean_convergence"
        Which metric to plot: "mean_convergence", "convergence_rate",
        "mean_compression_rate", "mean_entry_divergence"
    backend : str, optional
        "matplotlib" or "plotly". Uses configured default if None.
    figsize : tuple[int, int], default (10, 6)
        Figure size for matplotlib backend
    title : str, optional
        Plot title override

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure

    Examples
    --------
    >>> result = convergence_by_quantile(panel, n_quantiles=4)
    >>> fig = plot_convergence_by_quantile(result, metric="convergence_rate")
    """
    valid_metrics = list(_METRIC_LABELS.keys())
    if metric not in valid_metrics:
        raise ValueError(f"metric must be one of {valid_metrics!r}, got {metric!r}")

    if quantile_df.empty:
        raise ValueError("quantile_df is empty — nothing to plot")

    backend = check_backend(backend)
    config = get_config()

    if title is None:
        title = f"Convergence by Quantile — {_METRIC_LABELS[metric]}"

    # Determine ordering for quantile labels on the x-axis
    label_order = (
        quantile_df.sort_values("quantile")["quantile_label"].unique().tolist()
    )
    horizons = sorted(quantile_df["horizon"].unique())

    if backend == "matplotlib":
        return _plot_quantile_matplotlib(
            quantile_df=quantile_df,
            metric=metric,
            label_order=label_order,
            horizons=horizons,
            title=title,
            figsize=figsize,
            config=config,
        )
    else:
        return _plot_quantile_plotly(
            quantile_df=quantile_df,
            metric=metric,
            label_order=label_order,
            horizons=horizons,
            title=title,
            figsize=figsize,
        )


def _plot_quantile_matplotlib(
    quantile_df: pd.DataFrame,
    metric: str,
    label_order: list[str],
    horizons: list[int],
    title: str,
    figsize: tuple[int, int],
    config: Any,
) -> PlotFigure:
    """Matplotlib implementation of grouped bar chart for quantile convergence."""
    import matplotlib.pyplot as plt

    fig, ax = create_figure(figsize=figsize, backend="matplotlib")

    n_horizons = len(horizons)
    n_labels = len(label_order)
    bar_width = 0.8 / max(n_horizons, 1)
    x = np.arange(n_labels)

    for i, h in enumerate(horizons):
        h_data = quantile_df[quantile_df["horizon"] == h]
        values = [
            float(
                h_data.loc[h_data["quantile_label"] == lbl, metric].iloc[0]
                if not h_data.loc[h_data["quantile_label"] == lbl, metric].empty
                else float("nan")
            )
            for lbl in label_order
        ]
        offset = (i - n_horizons / 2 + 0.5) * bar_width
        color = get_horizon_color(h)
        ax.bar(
            x + offset,
            values,
            width=bar_width,
            label=f"M+{h}",
            color=color,
            alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(label_order)
    ax.set_xlabel("Divergence Quantile")
    ax.set_ylabel(_METRIC_LABELS[metric])
    ax.set_title(title)
    ax.legend(title="Horizon")
    ax.grid(True, alpha=config.grid_alpha, axis="y")

    plt.tight_layout()
    return fig


def _plot_quantile_plotly(
    quantile_df: pd.DataFrame,
    metric: str,
    label_order: list[str],
    horizons: list[int],
    title: str,
    figsize: tuple[int, int],
) -> PlotFigure:
    """Plotly implementation of grouped bar chart for quantile convergence."""
    import plotly.graph_objects as go

    fig = go.Figure()

    for h in horizons:
        h_data = quantile_df[quantile_df["horizon"] == h]
        values = [
            float(
                h_data.loc[h_data["quantile_label"] == lbl, metric].iloc[0]
                if not h_data.loc[h_data["quantile_label"] == lbl, metric].empty
                else float("nan")
            )
            for lbl in label_order
        ]
        fig.add_trace(
            go.Bar(
                x=label_order,
                y=values,
                name=f"M+{h}",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"Horizon: M+{h}<br>"
                    f"{_METRIC_LABELS[metric]}: %{{y:.4f}}<br>"
                    "<extra></extra>"
                ),
            )
        )

    width = int(figsize[0] * 80)
    height = int(figsize[1] * 80)

    fig.update_layout(
        title=title,
        xaxis_title="Divergence Quantile",
        yaxis_title=_METRIC_LABELS[metric],
        barmode="group",
        width=width,
        height=height,
        legend_title="Horizon",
    )

    return fig
