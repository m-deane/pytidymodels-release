"""
Variable deep-dive dashboards.

Provides comprehensive single-variable analysis dashboards combining:
- Distribution visualization
- Partial dependence with confidence bands
- SHAP dependence plots
- Statistical summary with significance
"""

from typing import Optional, List, Dict, Union, TYPE_CHECKING
import pandas as pd
import numpy as np
import warnings

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_variable_deepdive(
    feature_name: str,
    data: pd.DataFrame,
    pdp_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    coefficients_df: Optional[pd.DataFrame] = None,
    shap_values: Optional[pd.DataFrame] = None,
    causal_classification: Optional[pd.DataFrame] = None,
    target_col: str = "target",
    title: Optional[str] = None,
    height: int = 800,
    width: int = 1200,
) -> "go.Figure":
    """
    Create comprehensive single-variable deep-dive dashboard.

    Layout (2x2):
    - Top-left: Distribution (histogram + box plot)
    - Top-right: Partial Dependence (with confidence band + data rug)
    - Bottom-left: SHAP Dependence (if available)
    - Bottom-right: Statistical Summary Table

    Parameters
    ----------
    feature_name : str
        Name of feature to analyze
    data : pd.DataFrame
        Original data with feature and target
    pdp_df : pd.DataFrame
        PDP DataFrame for this feature (from analyze_relationships)
    importance_df : pd.DataFrame
        Importance DataFrame (from analyze_importance)
    coefficients_df : pd.DataFrame, optional
        Coefficients DataFrame for linear models
    shap_values : pd.DataFrame, optional
        SHAP values DataFrame with columns: observation_id, variable, shap_value
    causal_classification : pd.DataFrame, optional
        Causal classification DataFrame
    target_col : str
        Target variable name
    title : str, optional
        Dashboard title
    height : int
        Dashboard height
    width : int
        Dashboard width

    Returns
    -------
    plotly.graph_objects.Figure
        Comprehensive deep-dive dashboard

    Examples
    --------
    >>> pdps = story.analyze_relationships(features=['temperature'])
    >>> importance = story.analyze_importance()
    >>> fig = plot_variable_deepdive(
    ...     'temperature', train_data, pdps['temperature'],
    ...     importance, coefficients_df=coeffs
    ... )
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        from scipy import stats
    except ImportError:
        raise ImportError("Plotly and scipy required")

    if title is None:
        title = f"Variable Deep-Dive: {feature_name}"

    # Validate feature exists
    if feature_name not in data.columns:
        raise ValueError(f"Feature '{feature_name}' not in data")

    feature_data = data[feature_name].dropna()

    # Determine subplot configuration based on available data
    has_shap = (
        shap_values is not None and feature_name in shap_values.get("variable", pd.Series()).values
    )

    if has_shap:
        subplot_titles = (
            f"Distribution of {feature_name}",
            "Partial Dependence",
            "SHAP Dependence",
            "Statistical Summary",
        )
        specs = [
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "table"}],
        ]
    else:
        subplot_titles = (
            f"Distribution of {feature_name}",
            "Partial Dependence",
            "Feature vs Target",
            "Statistical Summary",
        )
        specs = [
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "scatter"}, {"type": "table"}],
        ]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=subplot_titles,
        specs=specs,
        vertical_spacing=0.12,
        horizontal_spacing=0.10,
        row_heights=[0.5, 0.5],
    )

    # ========== TOP-LEFT: Distribution ==========
    # Histogram
    fig.add_trace(
        go.Histogram(
            x=feature_data,
            nbinsx=30,
            marker=dict(color="#3498DB", line=dict(color="white", width=1)),
            opacity=0.7,
            showlegend=False,
            name="Distribution",
        ),
        row=1,
        col=1,
    )

    # Add box plot on top
    fig.add_trace(
        go.Box(
            x=feature_data,
            y=[""] * len(feature_data),
            orientation="h",
            marker=dict(color="#2980B9"),
            boxpoints="outliers",
            showlegend=False,
            name="Box Plot",
        ),
        row=1,
        col=1,
    )

    # ========== TOP-RIGHT: PDP with confidence band ==========
    if pdp_df is not None and len(pdp_df) > 0:
        x_values = pdp_df["feature_value"].values
        y_values = pdp_df["effect"].values

        # Add confidence band if available
        if "effect_lower" in pdp_df.columns and "effect_upper" in pdp_df.columns:
            # Upper bound
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=pdp_df["effect_upper"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=2,
            )
            # Lower bound with fill
            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=pdp_df["effect_lower"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(52, 152, 219, 0.2)",
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=2,
            )

        # Main PDP line
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",
                line=dict(color="#3498DB", width=3),
                name="Partial Dependence",
                showlegend=False,
                hovertemplate=f"{feature_name}: %{{x:.3f}}<br>Effect: %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Add data rug (marks showing actual data distribution)
        rug_y = np.min(y_values) - (np.max(y_values) - np.min(y_values)) * 0.05
        fig.add_trace(
            go.Scatter(
                x=feature_data.sample(min(100, len(feature_data)), random_state=42),
                y=[rug_y] * min(100, len(feature_data)),
                mode="markers",
                marker=dict(symbol="line-ns", size=8, color="#34495E", opacity=0.5),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )

        # Add relationship type annotation
        if "relationship_type" in pdp_df.columns:
            rel_type = pdp_df["relationship_type"].iloc[0]
            r2 = pdp_df.get("linear_r_squared", pd.Series([np.nan])).iloc[0]
            annotation_text = f"Type: {rel_type}"
            if not pd.isna(r2):
                annotation_text += f" (R²={r2:.3f})"

            fig.add_annotation(
                text=annotation_text,
                xref="x2",
                yref="y2",
                x=x_values.mean(),
                y=y_values.max(),
                showarrow=False,
                font=dict(size=10, color="#7F8C8D"),
                bgcolor="rgba(255,255,255,0.8)",
            )

    # ========== BOTTOM-LEFT: SHAP Dependence or Feature vs Target ==========
    if has_shap:
        # SHAP dependence plot
        feature_shap = shap_values[shap_values["variable"] == feature_name]
        if len(feature_shap) > 0:
            # Need to match SHAP values to feature values
            # Assume shap_values has observation indices that match data
            shap_vals = feature_shap["shap_value"].values
            # Sample if too many points
            if len(shap_vals) > 500:
                indices = np.random.choice(len(shap_vals), 500, replace=False)
                shap_vals_sample = shap_vals[indices]
                feature_vals_sample = (
                    feature_data.iloc[indices].values
                    if len(feature_data) == len(shap_vals)
                    else feature_data.sample(500).values
                )
            else:
                shap_vals_sample = shap_vals
                feature_vals_sample = feature_data.values[: len(shap_vals)]

            fig.add_trace(
                go.Scatter(
                    x=feature_vals_sample,
                    y=shap_vals_sample,
                    mode="markers",
                    marker=dict(size=5, color="#3498DB", opacity=0.6),
                    showlegend=False,
                    hovertemplate=f"{feature_name}: %{{x:.3f}}<br>SHAP: %{{y:.3f}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

            # Add horizontal line at 0
            fig.add_shape(
                type="line",
                x0=feature_vals_sample.min(),
                x1=feature_vals_sample.max(),
                y0=0,
                y1=0,
                line=dict(color="#BDC3C7", width=2, dash="dash"),
                row=2,
                col=1,
            )
    else:
        # Feature vs Target scatter
        if target_col in data.columns:
            target_data = data[target_col].dropna()
            # Align by index
            common_idx = feature_data.index.intersection(target_data.index)
            x_vals = feature_data.loc[common_idx].values
            y_vals = target_data.loc[common_idx].values

            # Sample if too many
            if len(x_vals) > 500:
                indices = np.random.choice(len(x_vals), 500, replace=False)
                x_vals = x_vals[indices]
                y_vals = y_vals[indices]

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="markers",
                    marker=dict(size=5, color="#3498DB", opacity=0.5),
                    showlegend=False,
                    hovertemplate=f"{feature_name}: %{{x:.3f}}<br>{target_col}: %{{y:.3f}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

    # ========== BOTTOM-RIGHT: Statistical Summary ==========
    summary_rows = []
    summary_values = []

    # Importance rank
    feat_imp = importance_df[importance_df["feature"] == feature_name]
    if len(feat_imp) > 0:
        rank = feat_imp.iloc[0]["rank"]
        importance = feat_imp.iloc[0]["importance"]
        category = feat_imp.iloc[0]["importance_category"]
        summary_rows.append("Importance Rank")
        summary_values.append(f"#{int(rank)} ({category})")
        summary_rows.append("Importance Score")
        summary_values.append(f"{importance:.4f}")

    # Coefficient and significance (for linear models)
    if coefficients_df is not None:
        # Handle both column naming conventions: 'term'/'estimate' vs 'variable'/'coefficient'
        coef_df = coefficients_df.copy()
        if "term" in coef_df.columns and "variable" not in coef_df.columns:
            coef_df = coef_df.rename(columns={"term": "variable"})
        if "estimate" in coef_df.columns and "coefficient" not in coef_df.columns:
            coef_df = coef_df.rename(columns={"estimate": "coefficient"})
        feat_coef = coef_df[coef_df["variable"] == feature_name]
        if len(feat_coef) > 0:
            coef = feat_coef.iloc[0]["coefficient"]
            summary_rows.append("Coefficient")
            summary_values.append(f"{coef:.4f}")

            if "std_error" in feat_coef.columns:
                se = feat_coef.iloc[0]["std_error"]
                summary_rows.append("Std Error")
                summary_values.append(f"{se:.4f}")

            if "p_value" in feat_coef.columns:
                p = feat_coef.iloc[0]["p_value"]
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                summary_rows.append("p-value")
                summary_values.append(f"{p:.4f} {stars}")

            if "conf_low" in feat_coef.columns and "conf_high" in feat_coef.columns:
                ci_low = feat_coef.iloc[0]["conf_low"]
                ci_high = feat_coef.iloc[0]["conf_high"]
                summary_rows.append("95% CI")
                summary_values.append(f"[{ci_low:.3f}, {ci_high:.3f}]")

            if "vif" in feat_coef.columns:
                vif = feat_coef.iloc[0]["vif"]
                vif_status = "" if vif < 5 else " (CHECK)" if vif < 10 else " (HIGH)"
                summary_rows.append("VIF")
                summary_values.append(f"{vif:.2f}{vif_status}")

    # Causal classification
    if causal_classification is not None:
        feat_causal = causal_classification[causal_classification["feature"] == feature_name]
        if len(feat_causal) > 0:
            evidence = feat_causal.iloc[0]["causal_evidence"]
            source = feat_causal.iloc[0]["causal_source"]
            summary_rows.append("Causal Evidence")
            summary_values.append(f"{evidence.upper()} ({source})")

    # Distribution stats
    summary_rows.append("Mean")
    summary_values.append(f"{feature_data.mean():.4f}")
    summary_rows.append("Std Dev")
    summary_values.append(f"{feature_data.std():.4f}")
    summary_rows.append("Min / Max")
    summary_values.append(f"{feature_data.min():.2f} / {feature_data.max():.2f}")

    # Correlation with target
    if target_col in data.columns:
        corr = data[feature_name].corr(data[target_col])
        summary_rows.append(f"Corr with {target_col}")
        summary_values.append(f"{corr:.4f}")

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Statistic</b>", "<b>Value</b>"],
                fill_color="#34495E",
                font=dict(color="white", size=12),
                align="left",
            ),
            cells=dict(
                values=[summary_rows, summary_values],
                fill_color=[["white", "#F8F9FA"] * (len(summary_rows) // 2 + 1)][
                    : len(summary_rows)
                ],
                font=dict(size=11),
                align="left",
                height=25,
            ),
        ),
        row=2,
        col=2,
    )

    # Update axes labels
    fig.update_xaxes(title_text=feature_name, row=1, col=1, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(title_text="Count", row=1, col=1, gridcolor="rgba(0,0,0,0.1)")

    fig.update_xaxes(title_text=feature_name, row=1, col=2, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(title_text="Effect on Target", row=1, col=2, gridcolor="rgba(0,0,0,0.1)")

    if has_shap:
        fig.update_xaxes(title_text=feature_name, row=2, col=1, gridcolor="rgba(0,0,0,0.1)")
        fig.update_yaxes(title_text="SHAP Value", row=2, col=1, gridcolor="rgba(0,0,0,0.1)")
    else:
        fig.update_xaxes(title_text=feature_name, row=2, col=1, gridcolor="rgba(0,0,0,0.1)")
        fig.update_yaxes(title_text=target_col, row=2, col=1, gridcolor="rgba(0,0,0,0.1)")

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=20, color="#2C3E50"), x=0.5, xanchor="center"),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        showlegend=False,
    )

    return fig


def plot_variable_comparison(
    feature_names: List[str],
    data: pd.DataFrame,
    importance_df: pd.DataFrame,
    pdp_dfs: Dict[str, pd.DataFrame],
    coefficients_df: Optional[pd.DataFrame] = None,
    title: str = "Variable Comparison",
    height: int = 600,
    width: int = 1400,
) -> "go.Figure":
    """
    Compare multiple variables side-by-side.

    Creates a multi-column layout with one column per variable showing:
    - Distribution (mini histogram)
    - PDP plot
    - Key statistics

    Parameters
    ----------
    feature_names : list of str
        Features to compare
    data : pd.DataFrame
        Original data
    importance_df : pd.DataFrame
        Importance DataFrame
    pdp_dfs : dict
        PDP DataFrames for each feature
    coefficients_df : pd.DataFrame, optional
        Coefficients for linear models
    title : str
        Dashboard title
    height : int
        Dashboard height
    width : int
        Dashboard width

    Returns
    -------
    plotly.graph_objects.Figure
        Multi-variable comparison dashboard
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("Plotly required")

    n_features = len(feature_names)
    if n_features > 5:
        warnings.warn("Limiting comparison to first 5 features")
        feature_names = feature_names[:5]
        n_features = 5

    # Create subplots: 2 rows (distribution, PDP) x n_features columns
    fig = make_subplots(
        rows=2,
        cols=n_features,
        subplot_titles=[f"<b>{f}</b>" for f in feature_names] + [""] * n_features,
        vertical_spacing=0.15,
        horizontal_spacing=0.05,
        row_heights=[0.3, 0.7],
    )

    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6"]

    for idx, feature_name in enumerate(feature_names):
        col = idx + 1
        color = colors[idx % len(colors)]

        # Distribution (row 1)
        if feature_name in data.columns:
            feature_data = data[feature_name].dropna()
            fig.add_trace(
                go.Histogram(
                    x=feature_data,
                    nbinsx=20,
                    marker=dict(color=color, opacity=0.7),
                    showlegend=False,
                ),
                row=1,
                col=col,
            )

        # PDP (row 2)
        if feature_name in pdp_dfs:
            pdp_df = pdp_dfs[feature_name]
            fig.add_trace(
                go.Scatter(
                    x=pdp_df["feature_value"],
                    y=pdp_df["effect"],
                    mode="lines",
                    line=dict(color=color, width=2),
                    showlegend=False,
                    hovertemplate=f"{feature_name}: %{{x:.2f}}<br>Effect: %{{y:.2f}}<extra></extra>",
                ),
                row=2,
                col=col,
            )

        # Add importance/coefficient annotation
        annotation_parts = []

        # Importance
        feat_imp = importance_df[importance_df["feature"] == feature_name]
        if len(feat_imp) > 0:
            importance = feat_imp.iloc[0]["importance"]
            rank = int(feat_imp.iloc[0]["rank"])
            annotation_parts.append(f"Rank: #{rank}")

        # Coefficient
        if coefficients_df is not None:
            # Handle both column naming conventions: 'term'/'estimate' vs 'variable'/'coefficient'
            coef_df_comp = coefficients_df.copy()
            if "term" in coef_df_comp.columns and "variable" not in coef_df_comp.columns:
                coef_df_comp = coef_df_comp.rename(columns={"term": "variable"})
            if "estimate" in coef_df_comp.columns and "coefficient" not in coef_df_comp.columns:
                coef_df_comp = coef_df_comp.rename(columns={"estimate": "coefficient"})
            feat_coef = coef_df_comp[coef_df_comp["variable"] == feature_name]
            if len(feat_coef) > 0:
                coef = feat_coef.iloc[0]["coefficient"]
                p_val = feat_coef.iloc[0].get("p_value", np.nan)
                stars = ""
                if not pd.isna(p_val):
                    stars = (
                        "***"
                        if p_val < 0.001
                        else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
                    )
                annotation_parts.append(f"β={coef:.3f}{stars}")

        if annotation_parts:
            fig.add_annotation(
                text=" | ".join(annotation_parts),
                xref=f"x{col}" if col > 1 else "x",
                yref="paper",
                x=0.5,
                y=0.45,
                showarrow=False,
                font=dict(size=10, color="#7F8C8D"),
                xanchor="center",
            )

        # Update axes
        fig.update_xaxes(title_text="", row=1, col=col, showticklabels=False)
        fig.update_yaxes(title_text="", row=1, col=col, showticklabels=False)
        fig.update_xaxes(
            title_text=feature_name if col == (n_features // 2 + 1) else "", row=2, col=col
        )
        if col == 1:
            fig.update_yaxes(title_text="Effect", row=2, col=col)

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        showlegend=False,
    )

    return fig
