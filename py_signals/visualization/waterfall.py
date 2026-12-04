"""
Waterfall plot for SHAP-based divergence explanation.

Visualizes feature contributions to divergence using waterfall chart format,
showing how each feature pushes the prediction from the base value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from py_signals.visualization.config import PlotFigure, check_backend, get_config

if TYPE_CHECKING:
    from py_signals.explanation.shap_explainer import ExplanationResult


def plot_waterfall(
    explanation: ExplanationResult,
    max_features: int = 10,
    title: str | None = None,
    backend: str | None = None,
    figsize: tuple[float, float] | None = None,
    show_values: bool = True,
) -> PlotFigure:
    """
    Create a waterfall plot showing feature contributions to divergence.

    Visualizes how each feature's contribution pushes the prediction from
    the base value (average) to the final explained divergence.

    Parameters
    ----------
    explanation : ExplanationResult
        Explanation result from DivergenceExplainer.explain()
    max_features : int, default 10
        Maximum number of features to display
    title : str, optional
        Plot title. If None, auto-generates from explanation metadata.
    backend : str, optional
        Plotting backend ("matplotlib" or "plotly"). Uses config default if None.
    figsize : tuple, optional
        Figure size (width, height) in inches for matplotlib.
    show_values : bool, default True
        Whether to show contribution values on bars

    Returns
    -------
    matplotlib.figure.Figure or plotly.graph_objects.Figure
        The generated figure

    Examples
    --------
    >>> from py_signals.explanation import explain_divergence
    >>> from py_signals.visualization import plot_waterfall
    >>> explanation = explain_divergence(panel, "2025-01-15", "2025-03")
    >>> fig = plot_waterfall(explanation)
    >>> fig.savefig("waterfall.png")  # matplotlib
    >>> fig.show()  # plotly
    """
    config = get_config()
    backend = backend or config.default_backend
    check_backend(backend)

    if figsize is None:
        figsize = config.default_figsize

    # Extract contributions
    contributions = explanation.contributions[:max_features]

    if not contributions:
        raise ValueError("Explanation has no feature contributions to plot")

    # Auto-generate title
    if title is None:
        title = (
            f"Divergence Explanation: {explanation.target_period}\n"
            f"Date: {explanation.observation_date}"
        )

    if backend == "matplotlib":
        return _waterfall_matplotlib(
            explanation=explanation,
            contributions=contributions,
            title=title,
            figsize=figsize,
            show_values=show_values,
        )
    else:
        return _waterfall_plotly(
            explanation=explanation,
            contributions=contributions,
            title=title,
            figsize=figsize,
            show_values=show_values,
        )


def _waterfall_matplotlib(
    explanation: ExplanationResult,
    contributions: list,
    title: str,
    figsize: tuple[float, float],
    show_values: bool,
) -> PlotFigure:
    """Create waterfall plot with matplotlib."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)

    # Extract data
    features = [c.feature_name for c in contributions]
    values = [c.contribution for c in contributions]

    # Add base value and final value
    base_value = explanation.base_value
    final_value = base_value + sum(values)

    # Build waterfall data
    labels = ["Base"] + features + ["Final"]
    positions = list(range(len(labels)))

    # Starting values for bars
    starts = [0.0]  # Base starts at 0
    cumulative = base_value

    for v in values:
        if v >= 0:
            starts.append(cumulative)
        else:
            starts.append(cumulative + v)
        cumulative += v

    starts.append(0.0)  # Final starts at 0

    # Heights for bars
    heights = [base_value] + [abs(v) for v in values] + [final_value]

    # Colors: base=gray, positive=red (negative contrib to model is positive divergence)
    # Actually: positive contribution = pushes divergence higher = red
    # negative contribution = pushes divergence lower = blue
    colors = ["#666666"]  # Base
    for v in values:
        if v >= 0:
            colors.append("#FF6B6B")  # Positive contribution - red
        else:
            colors.append("#4DABF7")  # Negative contribution - blue
    colors.append("#2E7D32")  # Final - green

    # Create bars
    bars = ax.bar(
        positions,
        heights,
        bottom=starts,
        color=colors,
        edgecolor="white",
        linewidth=0.5,
    )

    # Add value labels
    if show_values:
        for i, (bar, h, s) in enumerate(zip(bars, heights, starts, strict=False)):
            if i == 0:  # Base
                label = f"{base_value:.2f}"
                y_pos = s + h / 2
            elif i == len(bars) - 1:  # Final
                label = f"{final_value:.2f}"
                y_pos = h / 2
            else:
                val = values[i - 1]
                label = f"{val:+.3f}"
                y_pos = s + h / 2

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                label,
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white" if abs(heights[i]) > 0.1 else "black",
            )

    # Connect bars with lines
    for i in range(len(bars) - 1):
        x1 = bars[i].get_x() + bars[i].get_width()
        x2 = bars[i + 1].get_x()

        if i == 0:
            y = base_value
        elif i < len(bars) - 1:
            y = starts[i] + heights[i]
        else:
            y = final_value

        ax.plot([x1, x2], [y, y], "k--", linewidth=0.5, alpha=0.5)

    # Add zero line
    ax.axhline(y=0, color="black", linewidth=0.8, alpha=0.3)

    # Labels and title
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Divergence Contribution")
    ax.set_title(title)

    # Add legend
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#666666", label="Base Value"),
        Patch(facecolor="#FF6B6B", label="Positive Contribution"),
        Patch(facecolor="#4DABF7", label="Negative Contribution"),
        Patch(facecolor="#2E7D32", label="Final Value"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)

    plt.tight_layout()
    return fig


def _waterfall_plotly(
    explanation: ExplanationResult,
    contributions: list,
    title: str,
    figsize: tuple[float, float],
    show_values: bool,
) -> PlotFigure:
    """Create waterfall plot with plotly."""
    import plotly.graph_objects as go

    # Extract data
    features = [c.feature_name for c in contributions]
    values = [c.contribution for c in contributions]

    base_value = explanation.base_value
    final_value = base_value + sum(values)

    # Build waterfall data for plotly
    # Plotly waterfall uses "relative" for intermediate values
    measures = ["absolute"] + ["relative"] * len(values) + ["total"]
    x_labels = ["Base"] + features + ["Final"]
    y_values = [base_value] + values + [final_value]

    # Create text for hover
    text = [f"{base_value:.3f}"]
    for v in values:
        text.append(f"{v:+.3f}")
    text.append(f"{final_value:.3f}")

    # Colors
    increasing_color = "#FF6B6B"  # Red for positive
    decreasing_color = "#4DABF7"  # Blue for negative
    total_color = "#2E7D32"  # Green for totals

    fig = go.Figure(
        go.Waterfall(
            name="Divergence",
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_values,
            text=text if show_values else None,
            textposition="outside",
            textfont={"size": 10},
            connector={"line": {"color": "rgb(63, 63, 63)", "width": 1, "dash": "dot"}},
            increasing={"marker": {"color": increasing_color}},
            decreasing={"marker": {"color": decreasing_color}},
            totals={"marker": {"color": total_color}},
            hovertemplate=("<b>%{x}</b><br>" "Value: %{y:.3f}<br>" "<extra></extra>"),
        )
    )

    # Update layout
    width, height = figsize[0] * 80, figsize[1] * 80  # Convert inches to pixels approx
    fig.update_layout(
        title={"text": title, "x": 0.5},
        width=width,
        height=height,
        yaxis_title="Divergence Contribution",
        showlegend=False,
        xaxis_tickangle=-45,
    )

    # Add zero line
    fig.add_hline(y=0, line_dash="solid", line_color="gray", opacity=0.3)

    return fig


def plot_feature_importance(
    explanation: ExplanationResult,
    max_features: int = 15,
    title: str | None = None,
    backend: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> PlotFigure:
    """
    Create horizontal bar chart of feature importance.

    Shows absolute contribution magnitude for each feature, useful for
    understanding which features drive divergence most strongly.

    Parameters
    ----------
    explanation : ExplanationResult
        Explanation result from DivergenceExplainer.explain()
    max_features : int, default 15
        Maximum number of features to display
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
        figsize = config.default_figsize

    # Sort contributions by absolute value
    contributions = sorted(
        explanation.contributions, key=lambda c: abs(c.contribution), reverse=True
    )[:max_features]

    if not contributions:
        raise ValueError("Explanation has no feature contributions to plot")

    features = [c.feature_name for c in contributions]
    values = [c.contribution for c in contributions]

    if title is None:
        title = f"Feature Importance: {explanation.target_period}"

    if backend == "matplotlib":
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)

        # Colors based on direction
        colors = ["#FF6B6B" if v >= 0 else "#4DABF7" for v in values]

        y_pos = np.arange(len(features))
        ax.barh(y_pos, values, color=colors, edgecolor="white", linewidth=0.5)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(features)
        ax.set_xlabel("Contribution to Divergence")
        ax.set_title(title)
        ax.axvline(x=0, color="black", linewidth=0.8, alpha=0.3)

        # Invert y-axis so highest importance is at top
        ax.invert_yaxis()

        plt.tight_layout()
        return fig

    else:
        import plotly.graph_objects as go

        colors = ["#FF6B6B" if v >= 0 else "#4DABF7" for v in values]

        fig = go.Figure(
            go.Bar(
                x=values,
                y=features,
                orientation="h",
                marker_color=colors,
                hovertemplate="<b>%{y}</b><br>Contribution: %{x:.3f}<extra></extra>",
            )
        )

        width, height = figsize[0] * 80, figsize[1] * 80
        fig.update_layout(
            title={"text": title, "x": 0.5},
            width=width,
            height=height,
            xaxis_title="Contribution to Divergence",
            yaxis={"autorange": "reversed"},
        )

        fig.add_vline(x=0, line_dash="solid", line_color="gray", opacity=0.3)

        return fig
