"""
Plotly-based visualizations for causal inference results.

Provides:
- plot_cate_distribution: Histogram of treatment effects
- plot_treatment_balance: Love plot of covariate balance (SMD)
- plot_propensity_overlap: Overlapping histograms of propensity scores
"""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects


def _get_theme_colors() -> dict:
    """Get default theme colors, falling back if py_visualize not available."""
    try:
        from py_visualize.themes import THEMES

        colors = THEMES["corporate"]["colors"]
        return {
            "primary": colors["primary"],
            "secondary": colors["secondary"],
            "success": colors["success"],
            "critical": colors["critical"],
            "text": colors["text"],
            "background": colors["background"],
            "paper": colors["paper"],
            "grid": colors["grid"],
        }
    except (ImportError, KeyError):
        return {
            "primary": "#1f77b4",
            "secondary": "#ff7f0e",
            "success": "#2ecc71",
            "critical": "#d62728",
            "text": "#2c3e50",
            "background": "#ffffff",
            "paper": "#f8f9fa",
            "grid": "rgba(0,0,0,0.1)",
        }


def plot_cate_distribution(
    cate_values: np.ndarray,
    title: str = "Distribution of Conditional Average Treatment Effects",
    nbins: int = 40,
) -> "plotly.graph_objects.Figure":
    """Plot histogram of estimated CATE values.

    Args:
        cate_values: Array of per-observation CATE estimates.
        title: Plot title.
        nbins: Number of histogram bins.

    Returns:
        Plotly Figure.
    """
    import plotly.graph_objects as go

    colors = _get_theme_colors()
    ate = float(np.mean(cate_values))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=cate_values,
            nbinsx=nbins,
            marker_color=colors["primary"],
            opacity=0.75,
            name="CATE",
        )
    )
    # Add vertical line for ATE
    fig.add_vline(
        x=ate,
        line_dash="dash",
        line_color=colors["critical"],
        annotation_text=f"ATE = {ate:.3f}",
        annotation_position="top right",
    )
    # Add zero reference line
    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color=colors["text"],
        opacity=0.5,
    )
    fig.update_layout(
        title=title,
        xaxis_title="Treatment Effect",
        yaxis_title="Count",
        template="plotly_white",
        plot_bgcolor=colors["background"],
        paper_bgcolor=colors["paper"],
        font=dict(color=colors["text"]),
    )
    return fig


def plot_treatment_balance(
    balance_df: pd.DataFrame,
    title: str = "Covariate Balance (Love Plot)",
    threshold: float = 0.1,
) -> "plotly.graph_objects.Figure":
    """Plot a Love plot showing standardized mean differences.

    Args:
        balance_df: DataFrame from balance_check() with columns:
            covariate, mean_treated, mean_control, smd.
        title: Plot title.
        threshold: SMD threshold for "good" balance (default 0.1).

    Returns:
        Plotly Figure.
    """
    import plotly.graph_objects as go

    colors = _get_theme_colors()

    # Sort by SMD descending
    df = balance_df.sort_values("smd", ascending=True)

    marker_colors = [
        colors["success"] if smd < threshold else colors["critical"] for smd in df["smd"]
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["covariate"],
            x=df["smd"],
            orientation="h",
            marker_color=marker_colors,
            name="SMD",
        )
    )
    # Add threshold line
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=colors["critical"],
        annotation_text=f"Threshold = {threshold}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Standardized Mean Difference",
        yaxis_title="Covariate",
        template="plotly_white",
        plot_bgcolor=colors["background"],
        paper_bgcolor=colors["paper"],
        font=dict(color=colors["text"]),
    )
    return fig


def plot_propensity_overlap(
    propensity_df: pd.DataFrame,
    title: str = "Propensity Score Overlap",
    nbins: int = 40,
) -> "plotly.graph_objects.Figure":
    """Plot overlapping histograms of propensity scores for treated and control.

    Args:
        propensity_df: DataFrame from overlap_check() with columns:
            propensity_score, treatment.
        title: Plot title.
        nbins: Number of histogram bins.

    Returns:
        Plotly Figure.
    """
    import plotly.graph_objects as go

    colors = _get_theme_colors()

    treated = propensity_df.loc[propensity_df["treatment"] == 1, "propensity_score"]
    control = propensity_df.loc[propensity_df["treatment"] == 0, "propensity_score"]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=control,
            nbinsx=nbins,
            marker_color=colors["primary"],
            opacity=0.6,
            name="Control",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=treated,
            nbinsx=nbins,
            marker_color=colors["secondary"],
            opacity=0.6,
            name="Treated",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Propensity Score",
        yaxis_title="Count",
        barmode="overlay",
        template="plotly_white",
        plot_bgcolor=colors["background"],
        paper_bgcolor=colors["paper"],
        font=dict(color=colors["text"]),
    )
    return fig
