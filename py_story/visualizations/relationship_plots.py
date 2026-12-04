"""
Variable-target relationship visualizations.

Provides PDP (Partial Dependence Plot), ICE (Individual Conditional Expectation),
and other relationship visualizations.
"""

from typing import Optional, Dict, List, TYPE_CHECKING
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_relationships(
    pdp_dfs: Dict[str, pd.DataFrame],
    features: Optional[List[str]] = None,
    ncols: int = 3,
    height_per_plot: int = 250,
    title: str = "Feature-Target Relationships",
    show_relationship_type: bool = True,
    show_rug: bool = False,
    show_confidence: bool = False,
    raw_data=None,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Create grid of relationship plots (PDPs).

    Parameters
    ----------
    pdp_dfs : dict
        Dictionary mapping feature → PDP DataFrame
        Each DataFrame must have: feature_value, effect
    features : list of str, optional
        Features to plot (default: all in pdp_dfs)
    ncols : int
        Number of columns in grid (default: 3)
    height_per_plot : int
        Height per subplot in pixels
    title : str
        Overall chart title
    show_relationship_type : bool
        Whether to show relationship type annotations
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Grid of line plots showing relationships

    Examples
    --------
    >>> pdps = story.analyze_relationships(features=['temp', 'promo', 'dow'])
    >>> fig = plot_relationships(pdps)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Get features to plot
    if features is None:
        features = list(pdp_dfs.keys())

    n_features = len(features)
    nrows = int(np.ceil(n_features / ncols))

    # Create subplots
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=features,
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
    )

    for idx, feature in enumerate(features):
        if feature not in pdp_dfs:
            continue

        df = pdp_dfs[feature]
        row = idx // ncols + 1
        col = idx % ncols + 1

        # Add PDP line
        fig.add_trace(
            go.Scatter(
                x=df["feature_value"],
                y=df["effect"],
                mode="lines",
                line=dict(color="#3498DB", width=2),
                name=feature,
                showlegend=False,
                hovertemplate=f"<b>{feature}</b><br>"
                + "Value: %{x:.2f}<br>"
                + "Effect: %{y:.2f}<extra></extra>",
            ),
            row=row,
            col=col,
        )

        # Add relationship type annotation if available
        if show_relationship_type and "relationship_type" in df.columns:
            rel_type = df["relationship_type"].iloc[0]

            # Map relationship type to user-friendly label
            type_labels = {
                "linear": "📈 Linear",
                "approximately_linear": "📈 ~Linear",
                "nonlinear": "〰️ Nonlinear",
                "threshold": "📊 Threshold",
                "unknown": "?",
            }
            label = type_labels.get(rel_type, rel_type)

            # Add annotation
            fig.add_annotation(
                text=label,
                xref=f"x{idx+1}" if idx > 0 else "x",
                yref=f"y{idx+1}" if idx > 0 else "y",
                x=df["feature_value"].mean(),
                y=df["effect"].max(),
                showarrow=False,
                font=dict(size=10, color="#7F8C8D"),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="#BDC3C7",
                borderwidth=1,
                borderpad=3,
            )

        # Update axes
        fig.update_xaxes(
            title_text=feature, row=row, col=col, showgrid=True, gridcolor="rgba(0,0,0,0.1)"
        )
        fig.update_yaxes(
            title_text="Effect" if col == 1 else "",
            row=row,
            col=col,
            showgrid=True,
            gridcolor="rgba(0,0,0,0.1)",
        )

    # Update overall layout
    total_height = nrows * height_per_plot + 100
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        height=total_height,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_single_relationship(
    pdp_df: pd.DataFrame,
    feature_name: str,
    title: Optional[str] = None,
    height: int = 400,
    show_confidence: bool = False,
    show_histogram: bool = False,
    raw_data=None,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Create detailed plot for a single feature relationship.

    Parameters
    ----------
    pdp_df : pd.DataFrame
        PDP DataFrame with feature_value, effect columns
    feature_name : str
        Feature name for labeling
    title : str, optional
        Custom title (default: auto-generated)
    height : int
        Chart height in pixels
    show_confidence : bool
        Whether to show confidence bands (if available)
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Detailed line plot

    Examples
    --------
    >>> temp_pdp = pdps['temperature']
    >>> fig = plot_single_relationship(temp_pdp, 'temperature')
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    if title is None:
        title = f"Effect of {feature_name} on Target"

    fig = go.Figure()

    # Main PDP line
    fig.add_trace(
        go.Scatter(
            x=pdp_df["feature_value"],
            y=pdp_df["effect"],
            mode="lines",
            line=dict(color="#3498DB", width=3),
            name="Partial Dependence",
            hovertemplate=f"<b>{feature_name}</b><br>"
            + "Value: %{x:.2f}<br>"
            + "Effect: %{y:.2f}<extra></extra>",
        )
    )

    # Add confidence bands if available
    if show_confidence and "effect_lower" in pdp_df.columns:
        # Upper bound
        fig.add_trace(
            go.Scatter(
                x=pdp_df["feature_value"],
                y=pdp_df["effect_upper"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # Lower bound with fill
        fig.add_trace(
            go.Scatter(
                x=pdp_df["feature_value"],
                y=pdp_df["effect_lower"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(52, 152, 219, 0.2)",
                name="95% Confidence",
                hoverinfo="skip",
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(
            title=dict(text=feature_name, font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title=dict(text="Effect on Target", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add relationship type annotation if available
    if "relationship_type" in pdp_df.columns:
        rel_type = pdp_df["relationship_type"].iloc[0]
        r2 = pdp_df.get("linear_r_squared", pd.Series([np.nan])).iloc[0]

        annotation_text = f"Relationship: {rel_type}"
        if not pd.isna(r2):
            annotation_text += f" (R² = {r2:.3f})"

        fig.add_annotation(
            text=annotation_text,
            xref="paper",
            yref="paper",
            x=0.02,
            y=0.98,
            showarrow=False,
            font=dict(size=11, color="#7F8C8D"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#BDC3C7",
            borderwidth=1,
            borderpad=5,
            xanchor="left",
            yanchor="top",
        )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_ice(
    ice_df: pd.DataFrame,
    feature_name: str,
    title: Optional[str] = None,
    height: int = 400,
    sample_size: Optional[int] = None,
    show_average: bool = True,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Create Individual Conditional Expectation (ICE) plot.

    Parameters
    ----------
    ice_df : pd.DataFrame
        ICE DataFrame with feature_value and obs_* columns
    feature_name : str
        Feature name for labeling
    title : str, optional
        Custom title
    height : int
        Chart height in pixels
    sample_size : int, optional
        Show only N random observation curves (for performance)
    show_average : bool
        Whether to show average PDP line
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        ICE plot with individual curves

    Examples
    --------
    >>> ice_dfs = story.analyze_relationships(method='ice')
    >>> fig = plot_ice(ice_dfs['temperature'], 'temperature')
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    if title is None:
        title = f"Individual Effects of {feature_name}"

    fig = go.Figure()

    # Get observation columns
    obs_cols = [col for col in ice_df.columns if col.startswith("obs_")]

    # Sample if requested
    if sample_size is not None and len(obs_cols) > sample_size:
        obs_cols = np.random.choice(obs_cols, sample_size, replace=False).tolist()

    # Add individual curves (light, transparent)
    for obs_col in obs_cols:
        fig.add_trace(
            go.Scatter(
                x=ice_df["feature_value"],
                y=ice_df[obs_col],
                mode="lines",
                line=dict(color="#95A5A6", width=1),
                opacity=0.3,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Add average PDP if available and requested
    if show_average and "average" in ice_df.columns:
        fig.add_trace(
            go.Scatter(
                x=ice_df["feature_value"],
                y=ice_df["average"],
                mode="lines",
                line=dict(color="#E74C3C", width=3),
                name="Average Effect",
                hovertemplate=f"<b>{feature_name}</b><br>"
                + "Value: %{x:.2f}<br>"
                + "Avg Effect: %{y:.2f}<extra></extra>",
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(
            title=dict(text=feature_name, font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            title=dict(text="Effect on Target", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add info annotation
    fig.add_annotation(
        text=f"{len(obs_cols)} individual curves shown",
        xref="paper",
        yref="paper",
        x=0.02,
        y=0.98,
        showarrow=False,
        font=dict(size=11, color="#7F8C8D"),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor="#BDC3C7",
        borderwidth=1,
        borderpad=5,
        xanchor="left",
        yanchor="top",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig
