"""Plot components for the dashboard."""

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Literal
import logging

logger = logging.getLogger(__name__)

from py_visualize.dash.utils.data_processing import aggregate_by_date

# =============================================================================
# Theme Definitions - Emerald Dark and Emerald Light
# =============================================================================

THEME_EMERALD_DARK = {
    # Background colors
    "background": "#1e293b",  # Chart background (slate-800)
    "paper": "#0f172a",  # Main background (slate-900)
    "card": "rgba(30, 41, 59, 0.5)",  # Card background
    # Text colors
    "text": "#e2e8f0",  # Primary text (slate-200)
    "text_muted": "#94a3b8",  # Muted text (slate-400)
    "text_dim": "#64748b",  # Dim text (slate-500)
    # UI colors
    "grid": "#334155",  # Grid lines (slate-700)
    "border": "rgba(51, 65, 85, 0.5)",  # Borders (slate-700/50)
    "hover": "rgba(51, 65, 85, 0.3)",  # Hover state
    # Legend/tooltip backgrounds
    "legend_bg": "rgba(15, 23, 42, 0.95)",
    "tooltip_bg": "rgba(15, 23, 42, 0.95)",
    # Line/trace colors (same for both themes)
    "actual": "#ffffff",  # White for actuals
    "train": "#10b981",  # Emerald for train fitted
    "test": "#ef4444",  # Red for test predictions
    "forecast": "#8b5cf6",  # Violet for forecast
    "residual": "#f59e0b",  # Amber for residuals
    "positive_residual": "#10b981",
    "negative_residual": "#ef4444",
    # Accent/status colors
    "emerald": "#10b981",  # Emerald-500
    "emerald_dark": "#059669",  # Emerald-600
    "success": "#10b981",
    "warning": "#f59e0b",
    "error": "#ef4444",
    "info": "#3b82f6",
}

THEME_EMERALD_LIGHT = {
    # Background colors - softer, not stark white
    "background": "#f8fafc",  # Chart background (slate-50)
    "paper": "#f1f5f9",  # Main background (slate-100)
    "card": "rgba(248, 250, 252, 0.95)",  # Card background
    # Text colors - dark for readability
    "text": "#1e293b",  # Primary text (slate-800)
    "text_muted": "#475569",  # Muted text (slate-600)
    "text_dim": "#64748b",  # Dim text (slate-500)
    # UI colors
    "grid": "#cbd5e1",  # Grid lines (slate-300)
    "border": "rgba(203, 213, 225, 0.6)",  # Borders (slate-300/60)
    "hover": "rgba(226, 232, 240, 0.5)",  # Hover state
    # Legend/tooltip backgrounds
    "legend_bg": "rgba(241, 245, 249, 0.95)",
    "tooltip_bg": "rgba(241, 245, 249, 0.95)",
    # Line/trace colors - slightly adjusted for light background
    "actual": "#0f172a",  # Dark for actuals on light bg
    "train": "#059669",  # Darker emerald for contrast
    "test": "#dc2626",  # Darker red for contrast
    "forecast": "#7c3aed",  # Darker violet
    "residual": "#d97706",  # Darker amber
    "positive_residual": "#059669",
    "negative_residual": "#dc2626",
    # Accent/status colors
    "emerald": "#10b981",
    "emerald_dark": "#059669",
    "success": "#059669",
    "warning": "#d97706",
    "error": "#dc2626",
    "info": "#2563eb",
}

# Default theme (emerald dark for backwards compatibility)
COLORS = THEME_EMERALD_DARK

# Model colors (8-color palette for multi-model plots)
MODEL_COLORS = [
    "#10b981",
    "#f59e0b",
    "#3b82f6",
    "#ef4444",
    "#8b5cf6",
    "#ec4899",
    "#14b8a6",
    "#f97316",
]

# Light-optimized model colors (slightly darker for contrast)
MODEL_COLORS_LIGHT = [
    "#059669",
    "#d97706",
    "#2563eb",
    "#dc2626",
    "#7c3aed",
    "#db2777",
    "#0d9488",
    "#ea580c",
]


def get_theme_colors(theme: Literal["emerald_dark", "light"] = "emerald_dark") -> Dict[str, str]:
    """
    Get color dictionary for specified theme.

    Parameters
    ----------
    theme : str
        Theme name: 'emerald_dark' or 'light'

    Returns
    -------
    Dict[str, str]
        Dictionary of color values for the theme

    Examples
    --------
    >>> colors = get_theme_colors('light')
    >>> fig.update_layout(paper_bgcolor=colors['paper'])
    """
    if theme == "light":
        return THEME_EMERALD_LIGHT.copy()
    return THEME_EMERALD_DARK.copy()


def get_model_colors(theme: Literal["emerald_dark", "light"] = "emerald_dark") -> List[str]:
    """
    Get model color palette for specified theme.

    Parameters
    ----------
    theme : str
        Theme name: 'emerald_dark' or 'light'

    Returns
    -------
    List[str]
        List of 8 colors for multi-model plots
    """
    if theme == "light":
        return MODEL_COLORS_LIGHT.copy()
    return MODEL_COLORS.copy()


def apply_dark_theme(fig: go.Figure) -> go.Figure:
    """Apply Emerald Dark theme styling to figure.

    Deprecated: Use apply_theme() instead. This function is kept for backwards compatibility.
    """
    return apply_theme(fig, "emerald_dark")


def apply_emerald_dark_theme(fig: go.Figure) -> go.Figure:
    """
    Apply Emerald Dark theme to a Plotly figure.

    This is a convenience function for applying the dark theme.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to style

    Returns
    -------
    go.Figure
        Styled figure

    Examples
    --------
    >>> fig = go.Figure(data=[go.Scatter(x=[1,2,3], y=[1,2,3])])
    >>> fig = apply_emerald_dark_theme(fig)
    """
    return apply_theme(fig, "emerald_dark")


def apply_emerald_light_theme(fig: go.Figure) -> go.Figure:
    """
    Apply Emerald Light theme to a Plotly figure.

    This is a convenience function for applying the light theme.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to style

    Returns
    -------
    go.Figure
        Styled figure

    Examples
    --------
    >>> fig = go.Figure(data=[go.Scatter(x=[1,2,3], y=[1,2,3])])
    >>> fig = apply_emerald_light_theme(fig)
    """
    return apply_theme(fig, "light")


def apply_theme(
    fig: go.Figure, theme: Literal["emerald_dark", "light"] = "emerald_dark"
) -> go.Figure:
    """
    Apply Emerald theme styling to a Plotly figure.

    Supports both 'emerald_dark' and 'light' themes with comprehensive
    styling for backgrounds, text, grids, legends, and hover labels.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure to style
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Styled figure

    Examples
    --------
    >>> fig = go.Figure(data=[go.Scatter(x=[1,2,3], y=[1,2,3])])
    >>> fig = apply_theme(fig, 'light')
    """
    colors = get_theme_colors(theme)

    fig.update_layout(
        # Background colors
        paper_bgcolor=colors["background"],
        plot_bgcolor=colors["background"],
        # Font colors
        font_color=colors["text"],
        font=dict(family="Inter, -apple-system, system-ui, sans-serif", color=colors["text"]),
        # X-axis styling
        xaxis=dict(
            gridcolor=colors["grid"],
            griddash="dash",
            gridwidth=0.5,
            zerolinecolor=colors["grid"],
            linecolor=colors["border"],
            tickfont=dict(color=colors["text"]),
            title_font=dict(color=colors["text"]),
        ),
        # Y-axis styling
        yaxis=dict(
            gridcolor=colors["grid"],
            griddash="dash",
            gridwidth=0.5,
            zerolinecolor=colors["grid"],
            linecolor=colors["border"],
            tickfont=dict(color=colors["text"]),
            title_font=dict(color=colors["text"]),
        ),
        # Legend styling
        legend=dict(
            bgcolor=colors["legend_bg"],
            bordercolor=colors["border"],
            borderwidth=1,
            font=dict(size=10, color=colors["text"]),
        ),
        # Margins
        margin=dict(l=50, r=20, t=40, b=40),
        hovermode="x unified",
        # Hover label styling
        hoverlabel=dict(
            bgcolor=colors["tooltip_bg"],
            font_size=12,
            font_family="Inter, -apple-system, system-ui, sans-serif",
            font_color=colors["text"],
            bordercolor=colors["emerald"],
        ),
    )

    return fig


def get_plotly_template(theme: Literal["emerald_dark", "light"] = "emerald_dark") -> dict:
    """
    Get a Plotly template dictionary for the specified theme.

    This can be used with fig.update_layout(template=...) or
    passed to px.scatter(..., template=...).

    Parameters
    ----------
    theme : str
        Theme name: 'emerald_dark' or 'light'

    Returns
    -------
    dict
        Plotly template dictionary

    Examples
    --------
    >>> import plotly.express as px
    >>> template = get_plotly_template('light')
    >>> fig = px.scatter(df, x='x', y='y')
    >>> fig.update_layout(template=template)
    """
    colors = get_theme_colors(theme)

    return {
        "layout": {
            "paper_bgcolor": colors["background"],
            "plot_bgcolor": colors["background"],
            "font": {
                "family": "Inter, -apple-system, system-ui, sans-serif",
                "color": colors["text"],
            },
            "xaxis": {
                "gridcolor": colors["grid"],
                "griddash": "dash",
                "gridwidth": 0.5,
                "zerolinecolor": colors["grid"],
                "linecolor": colors["border"],
                "tickfont": {"color": colors["text"]},
                "title": {"font": {"color": colors["text"]}},
            },
            "yaxis": {
                "gridcolor": colors["grid"],
                "griddash": "dash",
                "gridwidth": 0.5,
                "zerolinecolor": colors["grid"],
                "linecolor": colors["border"],
                "tickfont": {"color": colors["text"]},
                "title": {"font": {"color": colors["text"]}},
            },
            "legend": {
                "bgcolor": colors["legend_bg"],
                "bordercolor": colors["border"],
                "borderwidth": 1,
                "font": {"size": 10, "color": colors["text"]},
            },
            "hoverlabel": {
                "bgcolor": colors["tooltip_bg"],
                "font": {
                    "size": 12,
                    "family": "Inter, -apple-system, system-ui, sans-serif",
                    "color": colors["text"],
                },
                "bordercolor": colors["emerald"],
            },
        }
    }


def create_time_series_plot(
    outputs: pd.DataFrame,
    model: Optional[str] = None,
    date_freq: str = "M",
    show_residuals: bool = False,
    height: int = 400,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create time series plot with actuals and fitted values (residuals shown separately).

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    model : str, optional
        Filter by model
    date_freq : str
        Date aggregation frequency
    show_residuals : bool
        Show residual bars (default False - use create_residuals_plot instead)
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)

    if outputs.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return apply_theme(fig, theme)

    df = outputs.copy()
    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]

    df["date"] = pd.to_datetime(df["date"])

    # Aggregate across groups to get single series per date/split
    # This fixes phantom traces from multiple groups showing as separate lines
    agg_cols = ["actuals", "fitted", "forecast", "residuals"]
    available_cols = [c for c in agg_cols if c in df.columns]

    # First aggregate by date and split (average across groups if multiple)
    if "split" in df.columns:
        agg_dict = {col: "mean" for col in available_cols}
        df = df.groupby(["date", "split"]).agg(agg_dict).reset_index()

    # Then apply date frequency aggregation if needed
    if date_freq not in ["D", "S"]:
        df = aggregate_by_date(
            df, freq=date_freq, value_columns=available_cols, group_columns=["split"]
        )
    elif date_freq == "S":
        # Aggregate by split only
        df = aggregate_by_date(df, freq="S", value_columns=available_cols, group_columns=None)

    # Create subplot if showing residuals (legacy mode)
    if show_residuals and "residuals" in df.columns:
        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.7, 0.3],
            shared_xaxes=True,
            vertical_spacing=0.05,
        )
    else:
        fig = go.Figure()

    # Add actuals line (theme-aware, 1.5px)
    # Deduplicate actuals by date to avoid phantom lines from train/test splits
    if "actuals" in df.columns:
        actuals_df = df[["date", "actuals"]].drop_duplicates(subset=["date"]).sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=actuals_df["date"],
                y=actuals_df["actuals"],
                mode="lines",
                name="Actuals",
                line=dict(color=theme_colors["actual"], width=1.5),
            ),
            row=1 if show_residuals else None,
            col=1 if show_residuals else None,
        )

    # Add fitted lines by split
    if "fitted" in df.columns and "split" in df.columns:
        for split in df["split"].unique():
            split_df = df[df["split"] == split]
            color = theme_colors.get(split, "#888888")

            fig.add_trace(
                go.Scatter(
                    x=split_df["date"],
                    y=split_df["fitted"],
                    mode="lines",
                    name=f"{split.title()} Fitted",
                    line=dict(color=color, width=2),
                ),
                row=1 if show_residuals else None,
                col=1 if show_residuals else None,
            )

    # Add residual bars (legacy mode)
    if show_residuals and "residuals" in df.columns:
        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=df["residuals"],
                name="Residuals",
                marker_color=theme_colors["residual"],
                opacity=0.7,
            ),
            row=2,
            col=1,
        )

        fig.update_yaxes(title_text="Value", row=1, col=1)
        fig.update_yaxes(title_text="Residuals", row=2, col=1)
        fig.update_xaxes(title_text="Date", row=2, col=1)
    else:
        fig.update_xaxes(title_text="Date")
        fig.update_yaxes(title_text="Value")

    fig.update_layout(
        height=height,
        title=f"Model: {model}" if model else "Time Series",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return apply_theme(fig, theme)


def create_residuals_plot(
    outputs: pd.DataFrame,
    model: Optional[str] = None,
    date_freq: str = "M",
    height: int = 200,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create separate residuals bar chart plot.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    model : str, optional
        Filter by model
    date_freq : str
        Date aggregation frequency
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure with residual bars
    """
    theme_colors = get_theme_colors(theme)

    if outputs.empty or "residuals" not in outputs.columns:
        fig = go.Figure()
        fig.add_annotation(text="No residuals available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    df = outputs.copy()
    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]

    df["date"] = pd.to_datetime(df["date"])

    # Aggregate across groups to get single series per date/split
    agg_cols = ["actuals", "fitted", "forecast", "residuals"]
    available_cols = [c for c in agg_cols if c in df.columns]

    # First aggregate by date and split (average across groups if multiple)
    if "split" in df.columns:
        agg_dict = {col: "mean" for col in available_cols}
        df = df.groupby(["date", "split"]).agg(agg_dict).reset_index()

    # Then apply date frequency aggregation if needed
    if date_freq not in ["D", "S"]:
        df = aggregate_by_date(
            df, freq=date_freq, value_columns=available_cols, group_columns=["split"]
        )
    elif date_freq == "S":
        # Aggregate by split only
        df = aggregate_by_date(df, freq="S", value_columns=available_cols, group_columns=None)

    fig = go.Figure()

    # Add residual bars with color based on sign
    if "residuals" in df.columns:
        # Sort by date for proper display
        df = df.sort_values("date")

        # Color positive residuals teal, negative residuals red
        colors = [
            theme_colors["positive_residual"] if r >= 0 else "#dc3545" for r in df["residuals"]
        ]

        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=df["residuals"],
                name="Residuals",
                marker_color=colors,
                opacity=0.7,
            )
        )

        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="#666666", line_width=1)

    fig.update_layout(
        height=height,
        title="Residuals",
        title_font_size=12,
        xaxis_title="Date",
        yaxis_title="Residuals",
        showlegend=False,
        margin=dict(l=50, r=20, t=35, b=40),
    )

    return apply_theme(fig, theme)


def create_multi_model_plot(
    outputs: pd.DataFrame,
    models: Optional[List[str]] = None,
    date_freq: str = "M",
    height: int = 400,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create multi-model comparison plot with date aggregation.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    models : list, optional
        List of models to show
    date_freq : str
        Date aggregation frequency: 'D', 'W', 'M', 'Q', 'Y', 'ML'
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)
    model_colors = get_model_colors(theme)

    if outputs.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return apply_theme(fig, theme)

    df = outputs.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Filter models
    if models is not None and "model" in df.columns:
        df = df[df["model"].isin(models)]

    # Apply date aggregation per model
    agg_cols = ["actuals", "fitted", "forecast", "residuals"]
    available_cols = [c for c in agg_cols if c in df.columns]

    # Use model_unique for grouping if available, else fall back to model
    group_col = "model_unique" if "model_unique" in df.columns else "model"

    if date_freq not in ["D", "S"] and group_col in df.columns:
        df = aggregate_by_date(
            df, freq=date_freq, value_columns=available_cols, group_columns=[group_col]
        )
    elif date_freq == "S" and group_col in df.columns:
        # Aggregate by split and model
        df = aggregate_by_date(
            df, freq="S", value_columns=available_cols, group_columns=[group_col]
        )

    fig = go.Figure()

    # Add actual line with enhanced visibility (glow effect + thicker line)
    if "actuals" in df.columns:
        # Get unique actuals per date (average across models)
        actuals_df = df.groupby("date")["actuals"].mean().reset_index().sort_values("date")

        # Add shadow/glow effect behind actual line (semi-transparent, thick)
        fig.add_trace(
            go.Scatter(
                x=actuals_df["date"],
                y=actuals_df["actuals"],
                mode="lines",
                name="_actual_shadow",  # Hidden from legend
                line=dict(color="rgba(255, 255, 255, 0.3)", width=8),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # Main actual line (theme-aware, prominent)
        fig.add_trace(
            go.Scatter(
                x=actuals_df["date"],
                y=actuals_df["actuals"],
                mode="lines",
                name="Actual",
                line=dict(color=theme_colors["actual"], width=3),
                legendrank=-1,  # Keep at top of legend
            )
        )

    # Add fitted lines for each model with distinct colors (all solid)
    MARKER_SYMBOLS = ["circle", "square", "diamond", "triangle-up", "cross", "x", "star"]

    # Use model_unique if available (already used for grouping above), else model
    model_col = (
        "model_unique"
        if "model_unique" in df.columns
        else ("model" if "model" in df.columns else None)
    )

    if model_col is not None and "fitted" in df.columns:
        model_list = df[model_col].unique()
        for i, model_id in enumerate(model_list):
            model_df = df[df[model_col] == model_id].sort_values("date")
            color = model_colors[i % len(model_colors)]

            # For many models, use markers to help distinguish
            mode = "lines" if len(model_list) <= 5 else "lines+markers"
            marker_symbol = MARKER_SYMBOLS[i % len(MARKER_SYMBOLS)]

            # Use model_unique for legend, truncate if too long
            legend_name = str(model_id)[:40] + "..." if len(str(model_id)) > 40 else str(model_id)

            fig.add_trace(
                go.Scatter(
                    x=model_df["date"],
                    y=model_df["fitted"],
                    mode=mode,
                    name=legend_name,
                    line=dict(color=color, width=2),
                    marker=(
                        dict(symbol=marker_symbol, size=4, color=color)
                        if mode == "lines+markers"
                        else None
                    ),
                )
            )

    fig.update_layout(
        height=height,
        title="Model Comparison: Fitted vs Actual",
        xaxis_title="Date",
        yaxis_title="Value",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            font=dict(size=9),
        ),
        margin=dict(l=50, r=120, t=50, b=40),
    )

    return apply_theme(fig, theme)


def create_multi_model_residuals_plot(
    outputs: pd.DataFrame,
    models: Optional[List[str]] = None,
    date_freq: str = "M",
    height: int = 250,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create multi-model residuals comparison plot.

    Shows residuals for multiple models as line plots over time.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with residuals column
    models : list, optional
        List of models to show
    date_freq : str
        Date aggregation frequency: 'D', 'W', 'M', 'Q', 'Y', 'ML'
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure with residuals line plots
    """
    theme_colors = get_theme_colors(theme)
    model_colors = get_model_colors(theme)

    if outputs.empty or "residuals" not in outputs.columns:
        fig = go.Figure()
        fig.add_annotation(text="No residuals available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    df = outputs.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Filter models
    if models is not None and "model" in df.columns:
        df = df[df["model"].isin(models)]

    # Apply date aggregation per model
    agg_cols = ["actuals", "fitted", "forecast", "residuals"]
    available_cols = [c for c in agg_cols if c in df.columns]

    # Use model_unique for grouping if available, else fall back to model
    group_col = "model_unique" if "model_unique" in df.columns else "model"

    if date_freq not in ["D", "S"] and group_col in df.columns:
        df = aggregate_by_date(
            df, freq=date_freq, value_columns=available_cols, group_columns=[group_col]
        )
    elif date_freq == "S" and group_col in df.columns:
        # Aggregate by split and model
        df = aggregate_by_date(
            df, freq="S", value_columns=available_cols, group_columns=[group_col]
        )

    fig = go.Figure()

    # For 'S' aggregation, use split as x-axis instead of date
    x_col = "split" if date_freq == "S" and "split" in df.columns else "date"

    if group_col in df.columns:
        model_list = df[group_col].unique()
        for i, model_id in enumerate(model_list):
            model_df = df[df[group_col] == model_id].sort_values(
                x_col if x_col == "date" else "split"
            )
            color = model_colors[i % len(model_colors)]

            # Truncate legend name if too long
            legend_name = model_id[:35] + "..." if len(str(model_id)) > 35 else str(model_id)

            fig.add_trace(
                go.Scatter(
                    x=model_df[x_col] if x_col == "split" else model_df["date"],
                    y=model_df["residuals"],
                    mode="lines",
                    name=legend_name,
                    line=dict(color=color, width=1.5),
                    opacity=0.85,
                )
            )
    else:
        # Single model fallback
        df = df.sort_values("date")
        fig.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["residuals"],
                mode="lines",
                name="Residuals",
                line=dict(color=theme_colors["residual"], width=2),
                opacity=0.85,
            )
        )

    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="#666666", line_width=1)

    fig.update_layout(
        height=height,
        title="Residuals Comparison",
        title_font_size=12,
        xaxis_title="Date",
        yaxis_title="Residuals",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            font=dict(size=8),
        ),
        margin=dict(l=50, r=120, t=50, b=40),
    )

    return apply_theme(fig, theme)


def create_residual_diagnostic_plots(
    outputs: pd.DataFrame,
    model: Optional[str] = None,
    height: int = 400,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create residual diagnostic plots (4 panel).

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    model : str, optional
        Filter by model
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure with 4 subplots
    """
    theme_colors = get_theme_colors(theme)

    if outputs.empty or "residuals" not in outputs.columns:
        fig = go.Figure()
        fig.add_annotation(text="No residuals available", showarrow=False)
        return apply_theme(fig, theme)

    df = outputs.copy()

    # Debug logging
    logger.debug(f"[Residual Diagnostics Render] Input shape: {df.shape}")
    logger.debug(f"[Residual Diagnostics Render] Model param: {model}")

    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]
        logger.debug(f"[Residual Diagnostics Render] After model filter: {df.shape}")

    # Use train residuals for diagnostics
    if "split" in df.columns:
        df = df[df["split"] == "train"]
        logger.debug(f"[Residual Diagnostics Render] After train filter: {df.shape}")

    residuals = df["residuals"].dropna().values
    fitted = df["fitted"].dropna().values if "fitted" in df.columns else np.arange(len(residuals))

    logger.debug(f"[Residual Diagnostics Render] Residuals array length: {len(residuals)}")

    # Check if we have data after filtering
    if len(residuals) == 0:
        fig = go.Figure()
        msg = "No residuals available."
        if df.empty:
            msg += " Data is empty after filtering."
        elif "residuals" not in df.columns:
            msg += " No 'residuals' column found."
        elif df["residuals"].isna().all():
            msg += " All residual values are NaN."
        else:
            msg += f" After dropna(), residuals array is empty. Original data had {len(df)} rows."
        fig.add_annotation(text=msg, showarrow=False, font=dict(size=12, color="#ff6b6b"))
        return apply_theme(fig, theme)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Residuals vs Fitted", "Q-Q Plot", "Scale-Location", "Residuals vs Order"),
    )

    # 1. Residuals vs Fitted
    fig.add_trace(
        go.Scatter(
            x=fitted[: len(residuals)],
            y=residuals,
            mode="markers",
            marker=dict(color=theme_colors["residual"], size=5),
            name="Residuals",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)

    # 2. Q-Q Plot
    from scipy import stats

    sorted_resid = np.sort(residuals)
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_resid)))

    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=sorted_resid,
            mode="markers",
            marker=dict(color=theme_colors["residual"], size=5),
            name="Q-Q",
        ),
        row=1,
        col=2,
    )
    # Add reference line
    fig.add_trace(
        go.Scatter(
            x=[-3, 3],
            y=[
                sorted_resid.mean() - 3 * sorted_resid.std(),
                sorted_resid.mean() + 3 * sorted_resid.std(),
            ],
            mode="lines",
            line=dict(color="red", dash="dash"),
            name="Reference",
        ),
        row=1,
        col=2,
    )

    # 3. Scale-Location
    sqrt_abs_resid = np.sqrt(np.abs(residuals))
    fig.add_trace(
        go.Scatter(
            x=fitted[: len(residuals)],
            y=sqrt_abs_resid,
            mode="markers",
            marker=dict(color=theme_colors["residual"], size=5),
            name="Scale-Location",
        ),
        row=2,
        col=1,
    )

    # 4. Residuals vs Order
    fig.add_trace(
        go.Scatter(
            x=np.arange(len(residuals)),
            y=residuals,
            mode="lines+markers",
            marker=dict(color=theme_colors["residual"], size=3),
            line=dict(color=theme_colors["residual"], width=1),
            name="Order",
        ),
        row=2,
        col=2,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=2)

    fig.update_layout(
        height=height,
        showlegend=False,
        title="Residual Diagnostics",
    )

    # Apply theme - need to update all 4 subplots explicitly
    fig = apply_theme(fig, theme)

    # Fix gridlines for all subplots (apply_theme only updates xaxis/yaxis, not xaxis2-4/yaxis2-4)
    grid_color = theme_colors["grid"]
    for i in range(1, 5):
        xaxis_key = f"xaxis{i}" if i > 1 else "xaxis"
        yaxis_key = f"yaxis{i}" if i > 1 else "yaxis"
        fig.update_layout(
            {
                xaxis_key: dict(
                    gridcolor=grid_color, griddash="dash", gridwidth=0.5, zerolinecolor=grid_color
                ),
                yaxis_key: dict(
                    gridcolor=grid_color, griddash="dash", gridwidth=0.5, zerolinecolor=grid_color
                ),
            }
        )

    return fig


def create_cv_plot(
    cv_results: pd.DataFrame,
    outputs: pd.DataFrame,
    height: int = 400,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create cross-validation plot showing actual vs CV fold fits.

    Parameters
    ----------
    cv_results : pd.DataFrame
        Cross-validation results
    outputs : pd.DataFrame
        Model outputs with actuals
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)
    model_colors = get_model_colors(theme)

    fig = go.Figure()

    # Add actual line (dashed, theme-aware, thicker)
    if "actuals" in outputs.columns and "date" in outputs.columns:
        df = outputs.copy()
        df["date"] = pd.to_datetime(df["date"])

        # Get unique actuals
        if "model" in df.columns:
            actual_df = df[df["model"] == df["model"].iloc[0]]
        else:
            actual_df = df

        fig.add_trace(
            go.Scatter(
                x=actual_df["date"],
                y=actual_df["actuals"],
                mode="lines",
                name="Actual",
                line=dict(color=theme_colors["actual"], width=4, dash="dash"),
            )
        )

    # Add CV fold fits if available
    if not cv_results.empty and "fold" in cv_results.columns:
        folds = cv_results["fold"].unique()
        for i, fold in enumerate(folds):
            fold_df = cv_results[cv_results["fold"] == fold]
            color = model_colors[i % len(model_colors)]

            if "date" in fold_df.columns and "fitted" in fold_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=fold_df["date"],
                        y=fold_df["fitted"],
                        mode="lines",
                        name=str(fold),
                        line=dict(color=color, width=1.5),
                    )
                )

    fig.update_layout(
        height=height,
        title="Selected Model Fitted vs Actual (CV Folds)",
        xaxis_title="Date",
        yaxis_title="Value",
        showlegend=True,
    )

    return apply_theme(fig, theme)


def create_scatterplot(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    color_var: Optional[str] = None,
    height: int = 400,
    title: Optional[str] = None,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create scatterplot for variable exploration.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        X-axis variable
    y_var : str
        Y-axis variable
    color_var : str, optional
        Variable for color coding
    height : int
        Plot height
    title : str, optional
        Plot title
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return apply_theme(fig, theme)

    if color_var and color_var in data.columns:
        fig = px.scatter(
            data,
            x=x_var,
            y=y_var,
            color=color_var,
            title=title or f"{y_var} vs {x_var}",
            height=height,
        )
    else:
        fig = px.scatter(
            data,
            x=x_var,
            y=y_var,
            title=title or f"{y_var} vs {x_var}",
            height=height,
        )

    fig.update_traces(marker=dict(size=12, opacity=0.7))

    return apply_theme(fig, theme)


def create_partial_residual_plot(
    partial_residuals: pd.DataFrame,
    variable: str,
    height: int = 400,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create partial residual plot.

    Parameters
    ----------
    partial_residuals : pd.DataFrame
        DataFrame with partial residuals and variable values
    variable : str
        Variable name
    height : int
        Plot height
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)

    if partial_residuals.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return apply_theme(fig, theme)

    fig = go.Figure()

    # Check for potential scale mismatch (near-perfect correlation indicates issue)
    scale_warning = False
    if variable in partial_residuals.columns and "partial_residual" in partial_residuals.columns:
        x_vals = partial_residuals[variable].dropna()
        y_vals = partial_residuals["partial_residual"].dropna()
        if len(x_vals) > 5 and len(y_vals) > 5 and len(x_vals) == len(y_vals):
            from scipy.stats import pearsonr

            r, _ = pearsonr(x_vals, y_vals)
            # If correlation is extremely high (>0.999) AND variable has large values,
            # likely a scale mismatch between raw data and normalized model
            if abs(r) > 0.999 and abs(x_vals.mean()) > 100:
                scale_warning = True

    # Color by split if available
    if "split" in partial_residuals.columns:
        split_colors = {
            "train": theme_colors["train"],
            "test": theme_colors["test"],
            "forecast": theme_colors["forecast"],
        }

        for split in partial_residuals["split"].unique():
            split_df = partial_residuals[partial_residuals["split"] == split]
            color = split_colors.get(split, "#888888")

            fig.add_trace(
                go.Scatter(
                    x=split_df[variable],
                    y=split_df["partial_residual"],
                    mode="markers",
                    name=f"Partial Residual - {split}",
                    marker=dict(color=color, size=12, opacity=0.7),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=partial_residuals[variable],
                y=partial_residuals["partial_residual"],
                mode="markers",
                name="Partial Residual",
                marker=dict(color=theme_colors["residual"], size=12, opacity=0.7),
            )
        )

    # Add trend line
    if len(partial_residuals) > 2:
        x_vals = partial_residuals[variable].dropna()
        y_vals = partial_residuals["partial_residual"].dropna()

        if len(x_vals) == len(y_vals) and len(x_vals) > 2:
            z = np.polyfit(x_vals, y_vals, 1)
            p = np.poly1d(z)
            x_line = np.linspace(x_vals.min(), x_vals.max(), 100)

            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=p(x_line),
                    mode="lines",
                    name="Trend",
                    line=dict(color="red", dash="dash", width=2),
                )
            )

    # Add scale mismatch warning annotation
    title_text = f"Partial Residuals - {variable}"
    if scale_warning:
        title_text = (
            f"<span style='color:orange'>⚠ Scale Mismatch?</span> Partial Residuals - {variable}"
        )
        fig.add_annotation(
            text="Near-perfect fit suggests scale mismatch. Use BAKED data (after recipe preprocessing).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.15,
            showarrow=False,
            font=dict(color="orange", size=10),
            align="center",
        )

    fig.update_layout(
        height=height,
        title=title_text,
        xaxis_title=variable,
        yaxis_title="Partial Residual",
    )

    return apply_theme(fig, theme)


def create_actual_vs_fitted_plot(
    outputs: pd.DataFrame,
    model_name: Optional[str] = None,
    height: int = 600,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create an Actual vs Fitted time series overlay plot.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with 'date', 'actuals', 'fitted', and optionally 'split' columns
    model_name : str, optional
        Model name for title
    height : int
        Plot height in pixels
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)

    fig = go.Figure()

    if outputs.empty or "actuals" not in outputs.columns or "fitted" not in outputs.columns:
        fig.add_annotation(
            text="No data available for Actual vs Fitted plot",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#666"),
        )
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    df = outputs.copy()

    # Ensure date is datetime and sorted
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        x_col = "date"
    else:
        df = df.reset_index()
        x_col = "index"

    # Get unique actuals per date (deduplicate across splits)
    actuals_df = df[["date" if "date" in df.columns else "index", "actuals"]].copy()
    actuals_df.columns = [x_col, "actuals"]
    actuals_df = actuals_df.drop_duplicates(subset=[x_col]).sort_values(x_col)

    # Add shadow/glow effect behind actual line (matches Model Comparison design)
    fig.add_trace(
        go.Scatter(
            x=actuals_df[x_col],
            y=actuals_df["actuals"],
            mode="lines",
            name="_actual_shadow",
            line=dict(color="rgba(255, 255, 255, 0.3)", width=8),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Main actual line (theme-aware, prominent - matches Model Comparison design)
    fig.add_trace(
        go.Scatter(
            x=actuals_df[x_col],
            y=actuals_df["actuals"],
            mode="lines",
            name="Actual",
            line=dict(color=theme_colors["actual"], width=3),
            legendrank=-1,
        )
    )

    # Add fitted by split if available
    if "split" in df.columns:
        for split in ["train", "test", "forecast"]:
            split_data = df[df["split"] == split]
            if not split_data.empty and "fitted" in split_data.columns:
                color = theme_colors.get(split, "#888888")
                # Add glow/shadow effect for fitted lines to make them stand out
                fig.add_trace(
                    go.Scatter(
                        x=split_data[x_col],
                        y=split_data["fitted"],
                        mode="lines",
                        name=f"_fitted_shadow_{split}",
                        line=dict(color=color, width=8),
                        opacity=0.3,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                # Main fitted line with increased width
                fig.add_trace(
                    go.Scatter(
                        x=split_data[x_col],
                        y=split_data["fitted"],
                        mode="lines",
                        name=f"Fitted ({split.title()})",
                        line=dict(color=color, width=3),
                    )
                )
    else:
        # No split info, just plot fitted with glow effect
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df["fitted"],
                mode="lines",
                name="_fitted_shadow",
                line=dict(color=theme_colors["train"], width=8),
                opacity=0.3,
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df[x_col],
                y=df["fitted"],
                mode="lines",
                name="Fitted",
                line=dict(color=theme_colors["train"], width=3),
            )
        )

    title = f"Actual vs Fitted - {model_name}" if model_name else "Actual vs Fitted"
    fig.update_layout(
        height=height,
        title=title,
        xaxis_title="Date" if x_col == "date" else "Index",
        yaxis_title="Value",
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            font=dict(size=9),
        ),
        margin=dict(l=50, r=120, t=50, b=40),
        hovermode="x unified",
    )

    return apply_theme(fig, theme)


def create_residuals_vs_fitted_plot(
    outputs: pd.DataFrame,
    model_name: Optional[str] = None,
    height: int = 600,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create a Residuals vs Fitted scatter plot to detect heteroscedasticity.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with 'residuals' and 'fitted' columns
    model_name : str, optional
        Model name for title
    height : int
        Plot height in pixels
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure
    """
    theme_colors = get_theme_colors(theme)

    fig = go.Figure()

    if outputs.empty or "residuals" not in outputs.columns or "fitted" not in outputs.columns:
        fig.add_annotation(
            text="No data available for Residuals vs Fitted plot",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#666"),
        )
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    df = outputs.copy()

    # Color by split if available
    if "split" in df.columns:
        for split in df["split"].unique():
            split_data = df[df["split"] == split]
            color = theme_colors.get(split, "#888888")
            fig.add_trace(
                go.Scatter(
                    x=split_data["fitted"],
                    y=split_data["residuals"],
                    mode="markers",
                    name=split.title(),
                    marker=dict(color=color, size=12, opacity=0.7),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=df["fitted"],
                y=df["residuals"],
                mode="markers",
                name="Residuals",
                marker=dict(color=theme_colors["residual"], size=12, opacity=0.7),
            )
        )

    # Add horizontal line at y=0
    fig.add_hline(y=0, line_dash="dash", line_color="red", line_width=1)

    # Add LOWESS smoother if enough data
    if len(df) > 10:
        try:
            from scipy.signal import savgol_filter

            sorted_df = df.sort_values("fitted")
            x_smooth = sorted_df["fitted"].values
            y_smooth = sorted_df["residuals"].values

            # Window length must be odd and less than data length
            window = min(51, len(y_smooth) // 2 * 2 + 1)
            if window >= 5:
                y_smoothed = savgol_filter(y_smooth, window, 3)
                fig.add_trace(
                    go.Scatter(
                        x=x_smooth,
                        y=y_smoothed,
                        mode="lines",
                        name="Smoother",
                        line=dict(
                            color="#f59e0b", width=3, dash="solid"
                        ),  # Amber, thicker, solid for visibility
                    )
                )
        except Exception as e:
            logger.debug(f"Smoother calculation skipped: {e}")

    title = f"Residuals vs Fitted - {model_name}" if model_name else "Residuals vs Fitted"
    fig.update_layout(
        height=height,
        title=title,
        xaxis_title="Fitted Values",
        yaxis_title="Residuals",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return apply_theme(fig, theme)


def create_acf_pacf_plot(
    outputs: pd.DataFrame,
    model_name: Optional[str] = None,
    max_lags: int = 40,
    height: int = 600,
    theme: Literal["emerald_dark", "light"] = "emerald_dark",
) -> go.Figure:
    """
    Create ACF and PACF plots for residuals to check for autocorrelation.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with 'residuals' column
    model_name : str, optional
        Model name for title
    max_lags : int
        Maximum number of lags to display
    height : int
        Plot height in pixels
    theme : str
        Theme name: 'emerald_dark' (default) or 'light'

    Returns
    -------
    go.Figure
        Plotly figure with ACF and PACF subplots
    """
    from plotly.subplots import make_subplots

    theme_colors = get_theme_colors(theme)

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Autocorrelation Function (ACF)",
            "Partial Autocorrelation Function (PACF)",
        ),
        vertical_spacing=0.15,
    )

    if outputs.empty or "residuals" not in outputs.columns:
        fig.add_annotation(
            text="No residuals data available for ACF/PACF plot",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#666"),
        )
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    residuals = outputs["residuals"].dropna().values

    if len(residuals) < 10:
        fig.add_annotation(
            text="Not enough data points for ACF/PACF (need at least 10)",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="#666"),
        )
        fig.update_layout(height=height)
        return apply_theme(fig, theme)

    n = len(residuals)
    max_lags = min(max_lags, n // 2 - 1)

    # Calculate ACF
    def calc_acf(x, nlags):
        n = len(x)
        mean = np.mean(x)
        var = np.var(x)

        # Protect against zero variance (constant series)
        if var < 1e-10:
            return np.ones(nlags + 1)  # Perfect autocorrelation for constant series

        acf_vals = []
        for k in range(nlags + 1):
            if k == 0:
                acf_vals.append(1.0)
            else:
                acf_vals.append(np.sum((x[:-k] - mean) * (x[k:] - mean)) / (n * var))
        return np.array(acf_vals)

    # Calculate PACF using Yule-Walker
    def calc_pacf(x, nlags):
        acf_vals = calc_acf(x, nlags)
        pacf_vals = [1.0]

        for k in range(1, nlags + 1):
            # Yule-Walker equations
            if k == 1:
                pacf_vals.append(acf_vals[1])
            else:
                # Build Toeplitz matrix
                r = acf_vals[:k]
                R = np.zeros((k, k))
                for i in range(k):
                    for j in range(k):
                        R[i, j] = acf_vals[abs(i - j)]
                try:
                    phi = np.linalg.solve(R, acf_vals[1 : k + 1])
                    pacf_vals.append(phi[-1])
                except (np.linalg.LinAlgError, ValueError):
                    pacf_vals.append(0.0)

        return np.array(pacf_vals)

    acf_vals = calc_acf(residuals, max_lags)
    pacf_vals = calc_pacf(residuals, max_lags)

    lags = np.arange(max_lags + 1)

    # Confidence interval (95%)
    conf_int = 1.96 / np.sqrt(n)

    # ACF plot
    for i, val in enumerate(acf_vals):
        color = theme_colors["actual"] if abs(val) <= conf_int or i == 0 else "red"
        fig.add_trace(
            go.Bar(
                x=[i],
                y=[val],
                marker_color=color,
                showlegend=False,
                width=0.3,
            ),
            row=1,
            col=1,
        )

    # Add confidence bands for ACF
    fig.add_hline(y=conf_int, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_hline(y=-conf_int, line_dash="dash", line_color="gray", row=1, col=1)
    fig.add_hline(y=0, line_color="black", line_width=0.5, row=1, col=1)

    # PACF plot
    for i, val in enumerate(pacf_vals):
        color = theme_colors["actual"] if abs(val) <= conf_int or i == 0 else "red"
        fig.add_trace(
            go.Bar(
                x=[i],
                y=[val],
                marker_color=color,
                showlegend=False,
                width=0.3,
            ),
            row=2,
            col=1,
        )

    # Add confidence bands for PACF
    fig.add_hline(y=conf_int, line_dash="dash", line_color="gray", row=2, col=1)
    fig.add_hline(y=-conf_int, line_dash="dash", line_color="gray", row=2, col=1)
    fig.add_hline(y=0, line_color="black", line_width=0.5, row=2, col=1)

    title = f"ACF/PACF of Residuals - {model_name}" if model_name else "ACF/PACF of Residuals"
    fig.update_layout(
        height=height,
        title=title,
        showlegend=False,
    )

    fig.update_xaxes(title_text="Lag", row=1, col=1)
    fig.update_xaxes(title_text="Lag", row=2, col=1)
    fig.update_yaxes(title_text="ACF", row=1, col=1)
    fig.update_yaxes(title_text="PACF", row=2, col=1)

    return apply_theme(fig, theme)
