"""
Unified dashboard for model storytelling.

Creates comprehensive 2x2 dashboard combining importance, relationships,
metrics, and causal information.
"""

from typing import Optional, Dict, TYPE_CHECKING
import pandas as pd

if TYPE_CHECKING:
    import plotly.graph_objects as go


def create_dashboard(
    importance_df: pd.DataFrame,
    pdp_dfs: Dict[str, pd.DataFrame],
    stats_df: pd.DataFrame,
    causal_classification: Optional[pd.DataFrame] = None,
    title: str = "Model Story Dashboard",
    height: int = 800,
    width: int = 1400,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Create unified 2x2 dashboard.

    Layout:
    - Top-left: Feature importance with causal indicators
    - Top-right: Top 3 relationship plots (PDPs)
    - Bottom-left: Performance metrics table
    - Bottom-right: Causal evidence summary

    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance from analyze_importance()
    pdp_dfs : dict
        Relationship DataFrames from analyze_relationships()
    stats_df : pd.DataFrame
        Statistics from extract_outputs()[2]
    causal_classification : pd.DataFrame, optional
        Causal classification from distinguish_causal_predictive()
    title : str
        Dashboard title
    height : int
        Dashboard height in pixels
    width : int
        Dashboard width in pixels
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive dashboard

    Examples
    --------
    >>> importance = story.analyze_importance(top_n=10)
    >>> pdps = story.analyze_relationships()
    >>> _, _, stats = story.fit.extract_outputs()
    >>> classification = story.distinguish_causal_predictive()
    >>>
    >>> fig = create_dashboard(importance, pdps, stats, classification)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Create 2x2 subplot grid
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Feature Importance & Causal Evidence",
            "Key Relationships (Top 3)",
            "Model Performance Metrics",
            "Causal vs Predictive Summary",
        ),
        specs=[[{"type": "bar"}, {"type": "scatter"}], [{"type": "table"}, {"type": "bar"}]],
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
        row_heights=[0.55, 0.45],
        column_widths=[0.5, 0.5],
    )

    # ========== TOP-LEFT: IMPORTANCE BAR CHART ==========
    top_features = importance_df.head(8).sort_values("importance", ascending=True)

    # Colors by category
    color_map = {"critical": "#E74C3C", "moderate": "#F39C12", "minor": "#95A5A6"}
    colors = top_features["importance_category"].map(color_map)

    # Causal markers
    if causal_classification is not None:
        causal_dict = dict(
            zip(causal_classification["feature"], causal_classification["causal_evidence"])
        )
        markers = [
            "🔗 " if causal_dict.get(f, "none") in ["strong", "moderate"] else ""
            for f in top_features["feature"]
        ]
        labels = [f"{m}{f}" for m, f in zip(markers, top_features["feature"])]
    else:
        labels = top_features["feature"].tolist()

    fig.add_trace(
        go.Bar(
            x=top_features["importance"],
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ========== TOP-RIGHT: TOP 3 RELATIONSHIPS ==========
    top_3_features = importance_df.head(3)["feature"].tolist()

    for feature in top_3_features:
        if feature in pdp_dfs:
            df = pdp_dfs[feature]
            fig.add_trace(
                go.Scatter(
                    x=df["feature_value"],
                    y=df["effect"],
                    mode="lines",
                    name=feature,
                    line=dict(width=2),
                    hovertemplate=f"<b>{feature}</b><br>Value: %{{x:.2f}}<br>Effect: %{{y:.2f}}<extra></extra>",
                ),
                row=1,
                col=2,
            )

    # ========== BOTTOM-LEFT: PERFORMANCE METRICS TABLE ==========
    # Extract key metrics
    metrics_data = []

    if "rmse" in stats_df.columns:
        rmse_val = stats_df["rmse"].iloc[0]
        metrics_data.append(["RMSE", f"{rmse_val:.3f}"])

    if "mae" in stats_df.columns:
        mae_val = stats_df["mae"].iloc[0]
        metrics_data.append(["MAE", f"{mae_val:.3f}"])

    if "rsq" in stats_df.columns:
        r2_val = stats_df["rsq"].iloc[0]
        metrics_data.append(["R²", f"{r2_val:.3f}"])
        metrics_data.append(["Variance Explained", f"{r2_val*100:.1f}%"])

    if "mape" in stats_df.columns:
        mape_val = stats_df["mape"].iloc[0]
        metrics_data.append(["MAPE", f"{mape_val:.1f}%"])

    # Add n_obs if available
    if "n_obs" in stats_df.columns:
        n_obs = stats_df["n_obs"].iloc[0]
        metrics_data.append(["Observations", f"{int(n_obs):,}"])

    if metrics_data:
        metrics_table = go.Table(
            header=dict(
                values=["<b>Metric</b>", "<b>Value</b>"],
                fill_color="#34495E",
                font=dict(color="white", size=13),
                align="left",
            ),
            cells=dict(
                values=list(zip(*metrics_data)),
                fill_color=[["#ECF0F1", "white"] * len(metrics_data)],
                font=dict(size=12),
                align="left",
                height=30,
            ),
        )
        fig.add_trace(metrics_table, row=2, col=1)

    # ========== BOTTOM-RIGHT: CAUSAL SUMMARY ==========
    if causal_classification is not None:
        # Count by evidence level
        evidence_counts = causal_classification["causal_evidence"].value_counts()

        evidence_labels = []
        evidence_values = []

        for level in ["strong", "moderate", "weak", "none"]:
            if level in evidence_counts.index:
                evidence_labels.append(level.capitalize())
                evidence_values.append(evidence_counts[level])

        colors_causal = {
            "Strong": "#27AE60",
            "Moderate": "#F39C12",
            "Weak": "#95A5A6",
            "None": "#E74C3C",
        }
        bar_colors = [colors_causal.get(l, "#BDC3C7") for l in evidence_labels]

        fig.add_trace(
            go.Bar(
                x=evidence_labels,
                y=evidence_values,
                marker=dict(color=bar_colors),
                showlegend=False,
                hovertemplate="<b>%{x} Causal Evidence</b><br>Features: %{y}<extra></extra>",
            ),
            row=2,
            col=2,
        )

    # ========== UPDATE LAYOUT ==========
    fig.update_xaxes(
        title_text="Importance", row=1, col=1, showgrid=True, gridcolor="rgba(0,0,0,0.1)"
    )
    fig.update_yaxes(title_text="", row=1, col=1)

    fig.update_xaxes(
        title_text="Feature Value", row=1, col=2, showgrid=True, gridcolor="rgba(0,0,0,0.1)"
    )
    fig.update_yaxes(title_text="Effect", row=1, col=2, showgrid=True, gridcolor="rgba(0,0,0,0.1)")

    fig.update_xaxes(title_text="Evidence Level", row=2, col=2, showgrid=False)
    fig.update_yaxes(
        title_text="# Features", row=2, col=2, showgrid=True, gridcolor="rgba(0,0,0,0.1)"
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="#2C3E50"), x=0.5, xanchor="center"),
        height=height,
        width=width,
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=0.52, xanchor="right", x=0.98, font=dict(size=10)
        ),
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        hovermode="closest",
    )

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig
