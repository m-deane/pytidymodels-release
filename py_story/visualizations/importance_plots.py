"""
Feature importance visualizations.

Provides bar charts and other visualizations for feature importance
with causal indicators and stakeholder-friendly formatting.
"""

from typing import Optional, TYPE_CHECKING
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_importance(
    importance_df: pd.DataFrame,
    top_n: Optional[int] = None,
    show_causal: bool = True,
    causal_classification: Optional[pd.DataFrame] = None,
    title: str = "Feature Importance",
    height: int = 500,
    color_critical: str = "#E74C3C",
    color_moderate: str = "#F39C12",
    color_minor: str = "#95A5A6",
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Create feature importance bar chart with causal indicators.

    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance DataFrame from ImportanceAnalyzer
        Must have columns: feature, importance, importance_category
    top_n : int, optional
        Show only top N features (default: all)
    show_causal : bool
        Whether to show causal indicators (default: True)
    causal_classification : pd.DataFrame, optional
        Causal classification from CausalAnalyzer
        Must have columns: feature, causal_evidence
    title : str
        Chart title
    height : int
        Chart height in pixels
    color_critical : str
        Color for critical features (top 20%)
    color_moderate : str
        Color for moderate features (next 30%)
    color_minor : str
        Color for minor features (bottom 50%)
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive bar chart

    Examples
    --------
    >>> from py_story.visualizations import plot_importance
    >>> importance = story.analyze_importance(top_n=10)
    >>> classification = story.distinguish_causal_predictive()
    >>> fig = plot_importance(importance, causal_classification=classification)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Filter to top N
    df = importance_df.copy()
    if top_n is not None:
        df = df.head(top_n)

    # Sort by importance (descending)
    df = df.sort_values("importance", ascending=True)  # Ascending for horizontal bars

    # Assign colors based on category
    color_map = {"critical": color_critical, "moderate": color_moderate, "minor": color_minor}
    colors = df["importance_category"].map(color_map)

    # Add causal markers if requested
    markers = []
    if show_causal and causal_classification is not None:
        causal_dict = dict(
            zip(causal_classification["feature"], causal_classification["causal_evidence"])
        )

        for feature in df["feature"]:
            evidence = causal_dict.get(feature, "none")
            if evidence in ["strong", "moderate"]:
                markers.append("🔗")
            else:
                markers.append("")
    else:
        markers = [""] * len(df)

    # Create labels with markers
    labels = [
        f"{marker} {feat}" if marker else feat for marker, feat in zip(markers, df["feature"])
    ]

    # Create hover text
    hover_text = []
    for idx, row in df.iterrows():
        text = f"<b>{row['feature']}</b><br>"
        text += f"Importance: {row['importance']:.3f}<br>"
        text += f"Category: {row['importance_category']}<br>"
        text += f"Rank: {row['rank']}"

        # Add causal info if available
        if show_causal and causal_classification is not None:
            causal_row = causal_classification[causal_classification["feature"] == row["feature"]]
            if len(causal_row) > 0:
                evidence = causal_row.iloc[0]["causal_evidence"]
                source = causal_row.iloc[0]["causal_source"]
                if evidence != "none":
                    text += f"<br>Causal: {evidence} ({source})"

        hover_text.append(text)

    # Create bar chart
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=df["importance"],
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(0,0,0,0.3)", width=1)),
            hovertemplate="%{hovertext}<extra></extra>",
            hovertext=hover_text,
        )
    )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(
            title=dict(text="Importance Score", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(title=dict(text="", font=dict(size=14, color="#34495E"))),
        height=height,
        hovermode="closest",
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=150, r=50, t=80, b=60),
    )

    # Add legend
    if show_causal:
        fig.add_annotation(
            text="🔗 = Causal evidence",
            xref="paper",
            yref="paper",
            x=1.0,
            y=-0.1,
            showarrow=False,
            font=dict(size=11, color="#7F8C8D"),
            xanchor="right",
        )

    # Add category legend
    fig.add_annotation(
        text=f"<span style='color:{color_critical}'>█</span> Critical  "
        f"<span style='color:{color_moderate}'>█</span> Moderate  "
        f"<span style='color:{color_minor}'>█</span> Minor",
        xref="paper",
        yref="paper",
        x=0.0,
        y=-0.1,
        showarrow=False,
        font=dict(size=11, color="#7F8C8D"),
        xanchor="left",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_importance_comparison(
    importance_dfs: dict,
    top_n: int = 10,
    title: str = "Feature Importance Comparison Across Models",
    height: int = 500,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Compare feature importance across multiple models.

    Parameters
    ----------
    importance_dfs : dict
        Dictionary mapping model_id → importance DataFrame
    top_n : int
        Show top N features (default: 10)
    title : str
        Chart title
    height : int
        Chart height in pixels
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped bar chart comparing importance across models

    Examples
    --------
    >>> importance_dfs = {
    ...     'linear_reg': story1.analyze_importance(top_n=10),
    ...     'rand_forest': story2.analyze_importance(top_n=10)
    ... }
    >>> fig = plot_importance_comparison(importance_dfs)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Get all unique features across models
    all_features = set()
    for df in importance_dfs.values():
        all_features.update(df.head(top_n)["feature"].tolist())

    # Create importance matrix
    importance_matrix = {}
    for model_id, df in importance_dfs.items():
        importance_dict = dict(zip(df["feature"], df["importance"]))
        importance_matrix[model_id] = importance_dict

    # Sort features by average importance
    feature_avg_importance = {}
    for feature in all_features:
        importances = [importance_matrix[model].get(feature, 0) for model in importance_matrix]
        feature_avg_importance[feature] = np.mean(importances)

    sorted_features = sorted(feature_avg_importance.items(), key=lambda x: x[1], reverse=True)[
        :top_n
    ]

    features = [f for f, _ in sorted_features]

    # Create traces for each model
    fig = go.Figure()

    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6"]

    for idx, (model_id, importance_dict) in enumerate(importance_matrix.items()):
        importances = [importance_dict.get(f, 0) for f in features]

        fig.add_trace(
            go.Bar(name=model_id, x=features, y=importances, marker_color=colors[idx % len(colors)])
        )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(title=dict(text="Feature", font=dict(size=14, color="#34495E"))),
        yaxis=dict(
            title=dict(text="Importance Score", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        height=height,
        barmode="group",
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig
