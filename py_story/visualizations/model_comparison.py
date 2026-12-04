"""
Multi-model comparison visualizations.

Provides dashboards and plots for comparing multiple models side-by-side,
including metrics comparison, coefficient comparison, and relationship differences.
"""

from typing import Optional, Dict, List, TYPE_CHECKING, Any
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_model_metrics_comparison(
    models_stats: Dict[str, pd.DataFrame],
    metrics: Optional[List[str]] = None,
    title: str = "Model Performance Comparison",
    height: int = 500,
    width: int = 900,
) -> "go.Figure":
    """
    Compare performance metrics across multiple models.

    Parameters
    ----------
    models_stats : dict
        Dictionary mapping model_id → stats DataFrame
        Each stats DataFrame should have metric columns (rmse, mae, rsq, etc.)
    metrics : list of str, optional
        Metrics to compare (default: ['rmse', 'mae', 'rsq'])
    title : str
        Chart title
    height : int
        Chart height in pixels
    width : int
        Chart width in pixels

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped bar chart comparing metrics

    Examples
    --------
    >>> stats_linear = linear_fit.extract_outputs()[2]
    >>> stats_rf = rf_fit.extract_outputs()[2]
    >>> fig = plot_model_metrics_comparison({
    ...     'Linear': stats_linear,
    ...     'Random Forest': stats_rf
    ... })
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    if metrics is None:
        metrics = ["rmse", "mae", "rsq"]

    # Filter to available metrics
    available_metrics = set()
    for stats_df in models_stats.values():
        available_metrics.update(stats_df.columns)
    metrics = [m for m in metrics if m in available_metrics]

    if len(metrics) == 0:
        raise ValueError("No specified metrics found in stats DataFrames")

    # Create subplot for each metric
    n_metrics = len(metrics)
    fig = make_subplots(
        rows=1, cols=n_metrics, subplot_titles=[m.upper() for m in metrics], horizontal_spacing=0.08
    )

    model_names = list(models_stats.keys())
    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]

    for col_idx, metric in enumerate(metrics):
        values = []
        for model_name in model_names:
            stats_df = models_stats[model_name]
            if metric in stats_df.columns:
                values.append(stats_df[metric].iloc[0])
            else:
                values.append(np.nan)

        bar_colors = [colors[i % len(colors)] for i in range(len(model_names))]

        fig.add_trace(
            go.Bar(
                x=model_names,
                y=values,
                marker=dict(color=bar_colors),
                showlegend=False,
                hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=col_idx + 1,
        )

        # Add best indicator (lowest for error metrics, highest for rsq)
        if len(values) > 0 and not all(np.isnan(values)):
            valid_values = [(v, i) for i, v in enumerate(values) if not np.isnan(v)]
            if metric in ["rmse", "mae", "mape", "mse"]:
                best_idx = min(valid_values, key=lambda x: x[0])[1]
            else:
                best_idx = max(valid_values, key=lambda x: x[0])[1]

            fig.add_annotation(
                text="Best",
                x=model_names[best_idx],
                y=values[best_idx],
                yshift=15,
                showarrow=False,
                font=dict(size=10, color="#27AE60"),
                xref=f"x{col_idx+1}" if col_idx > 0 else "x",
                yref=f"y{col_idx+1}" if col_idx > 0 else "y",
            )

        fig.update_yaxes(title_text=metric.upper(), row=1, col=col_idx + 1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        height=height,
        width=width,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return fig


def plot_coefficient_comparison(
    models_coefficients: Dict[str, pd.DataFrame],
    features: Optional[List[str]] = None,
    title: str = "Coefficient Comparison Across Models",
    height: int = 500,
    show_ci: bool = True,
) -> "go.Figure":
    """
    Compare coefficients across multiple models.

    Parameters
    ----------
    models_coefficients : dict
        Dictionary mapping model_id → coefficients DataFrame
        Each DataFrame should have: term, estimate, std_error (optional)
    features : list of str, optional
        Features to compare (default: top features by average abs coefficient)
    title : str
        Chart title
    height : int
        Chart height in pixels
    show_ci : bool
        Whether to show confidence intervals

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped bar chart comparing coefficients

    Examples
    --------
    >>> coefs_linear = linear_fit.extract_outputs()[1]
    >>> coefs_ridge = ridge_fit.extract_outputs()[1]
    >>> fig = plot_coefficient_comparison({
    ...     'OLS': coefs_linear,
    ...     'Ridge': coefs_ridge
    ... })
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Get all features across models
    # Support both 'term' and 'variable' column names
    all_features = set()
    for coef_df in models_coefficients.values():
        term_col = "term" if "term" in coef_df.columns else "variable"
        all_features.update(coef_df[term_col].values)

    # Remove intercept for comparison
    all_features.discard("Intercept")

    # Support both 'estimate' and 'coefficient' column names
    def get_coef_col(df):
        return "estimate" if "estimate" in df.columns else "coefficient"

    def get_term_col(df):
        return "term" if "term" in df.columns else "variable"

    # Select features to display
    if features is None:
        # Choose top features by average absolute coefficient
        feature_avg_coef = {}
        for feature in all_features:
            coefs = []
            for coef_df in models_coefficients.values():
                term_col = get_term_col(coef_df)
                coef_col = get_coef_col(coef_df)
                row = coef_df[coef_df[term_col] == feature]
                if len(row) > 0:
                    coefs.append(abs(row[coef_col].iloc[0]))
            if coefs:
                feature_avg_coef[feature] = np.mean(coefs)

        features = sorted(feature_avg_coef.keys(), key=lambda x: feature_avg_coef[x], reverse=True)[
            :10
        ]

    fig = go.Figure()
    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
    model_names = list(models_coefficients.keys())

    for model_idx, (model_name, coef_df) in enumerate(models_coefficients.items()):
        coef_values = []
        error_values = []
        term_col = get_term_col(coef_df)
        coef_col = get_coef_col(coef_df)

        for feature in features:
            row = coef_df[coef_df[term_col] == feature]
            if len(row) > 0:
                coef_values.append(row[coef_col].iloc[0])
                if show_ci and "std_error" in row.columns:
                    error_values.append(1.96 * row["std_error"].iloc[0])
                else:
                    error_values.append(0)
            else:
                coef_values.append(0)
                error_values.append(0)

        error_y = dict(
            type="data", array=error_values, visible=show_ci and any(e > 0 for e in error_values)
        )

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=features,
                y=coef_values,
                marker_color=colors[model_idx % len(colors)],
                error_y=error_y,
                hovertemplate=f"<b>{model_name}</b><br>" + "%{x}: %{y:.4f}<extra></extra>",
            )
        )

    # Add zero reference line
    fig.add_hline(y=0, line=dict(color="rgba(0,0,0,0.3)", width=1, dash="dash"))

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(title="Feature", tickangle=45),
        yaxis=dict(title="Coefficient Value", gridcolor="rgba(0,0,0,0.1)"),
        height=height,
        barmode="group",
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def create_model_comparison_dashboard(
    models_data: Dict[str, Dict[str, Any]],
    title: str = "Multi-Model Comparison Dashboard",
    height: int = 1000,
    width: int = 1400,
) -> "go.Figure":
    """
    Create comprehensive multi-model comparison dashboard.

    Layout:
    - Row 1: Performance metrics comparison | Top features comparison
    - Row 2: Coefficient comparison for top features
    - Row 3: R² comparison | Residual comparison

    Parameters
    ----------
    models_data : dict
        Dictionary mapping model_id → dict with keys:
        - 'outputs': outputs DataFrame from extract_outputs()
        - 'coefficients': coefficients DataFrame
        - 'stats': stats DataFrame
        - 'importance': importance DataFrame (optional)
    title : str
        Dashboard title
    height : int
        Dashboard height in pixels
    width : int
        Dashboard width in pixels

    Returns
    -------
    plotly.graph_objects.Figure
        Comprehensive comparison dashboard

    Examples
    --------
    >>> models = {
    ...     'Linear': {
    ...         'outputs': linear_outputs,
    ...         'coefficients': linear_coefs,
    ...         'stats': linear_stats,
    ...         'importance': linear_importance
    ...     },
    ...     'Random Forest': {...}
    ... }
    >>> fig = create_model_comparison_dashboard(models)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Performance Metrics",
            "Top Feature Importance",
            "Coefficient Comparison",
            "Feature Ranking Correlation",
            "R² Comparison",
            "Residual Distribution",
        ),
        specs=[
            [{"type": "bar"}, {"type": "bar"}],
            [{"type": "bar", "colspan": 2}, None],
            [{"type": "bar"}, {"type": "box"}],
        ],
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
        row_heights=[0.30, 0.35, 0.35],
    )

    model_names = list(models_data.keys())
    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]

    # ========== ROW 1, COL 1: PERFORMANCE METRICS ==========
    metrics = ["rmse", "mae"]
    for metric_idx, metric in enumerate(metrics):
        values = []
        for model_name in model_names:
            stats_df = models_data[model_name].get("stats")
            if stats_df is not None and metric in stats_df.columns:
                values.append(stats_df[metric].iloc[0])
            else:
                values.append(np.nan)

        fig.add_trace(
            go.Bar(
                name=metric.upper(),
                x=model_names,
                y=values,
                marker_color=colors[metric_idx],
                showlegend=True,
                legendgroup="metrics",
                hovertemplate=f"<b>%{{x}}</b><br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # ========== ROW 1, COL 2: TOP FEATURE IMPORTANCE ==========
    # Get union of top 5 features from each model
    all_top_features = set()
    for model_name in model_names:
        importance = models_data[model_name].get("importance")
        if importance is not None:
            all_top_features.update(importance.head(5)["feature"].tolist())

    top_features = list(all_top_features)[:8]

    for model_idx, model_name in enumerate(model_names):
        importance = models_data[model_name].get("importance")
        if importance is None:
            continue

        imp_values = []
        for feature in top_features:
            row = importance[importance["feature"] == feature]
            if len(row) > 0:
                imp_values.append(row["importance"].iloc[0])
            else:
                imp_values.append(0)

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=top_features,
                y=imp_values,
                marker_color=colors[model_idx],
                showlegend=True,
                legendgroup="importance",
                hovertemplate=f"<b>{model_name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    # ========== ROW 2: COEFFICIENT COMPARISON ==========
    # Helper functions for column name compatibility
    def get_term_col(df):
        return "term" if "term" in df.columns else "variable"

    def get_coef_col(df):
        return "estimate" if "estimate" in df.columns else "coefficient"

    # Get common features across linear models
    common_features = None
    for model_name in model_names:
        coefs = models_data[model_name].get("coefficients")
        if coefs is not None:
            term_col = get_term_col(coefs)
            features = set(coefs[term_col].values) - {"Intercept"}
            if common_features is None:
                common_features = features
            else:
                common_features = common_features.intersection(features)

    if common_features:
        # Sort by average absolute coefficient
        feature_avg_coef = {}
        for feature in common_features:
            coef_values = []
            for model_name in model_names:
                coefs = models_data[model_name].get("coefficients")
                if coefs is not None:
                    term_col = get_term_col(coefs)
                    coef_col = get_coef_col(coefs)
                    row = coefs[coefs[term_col] == feature]
                    if len(row) > 0:
                        coef_values.append(abs(row[coef_col].iloc[0]))
            if coef_values:
                feature_avg_coef[feature] = np.mean(coef_values)

        sorted_features = sorted(
            feature_avg_coef.keys(), key=lambda x: feature_avg_coef[x], reverse=True
        )[:8]

        for model_idx, model_name in enumerate(model_names):
            coefs = models_data[model_name].get("coefficients")
            if coefs is None:
                continue

            term_col = get_term_col(coefs)
            coef_col = get_coef_col(coefs)
            coef_values = []
            for feature in sorted_features:
                row = coefs[coefs[term_col] == feature]
                if len(row) > 0:
                    coef_values.append(row[coef_col].iloc[0])
                else:
                    coef_values.append(0)

            fig.add_trace(
                go.Bar(
                    name=model_name,
                    x=sorted_features,
                    y=coef_values,
                    marker_color=colors[model_idx],
                    showlegend=False,
                    hovertemplate=f"<b>{model_name}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>",
                ),
                row=2,
                col=1,
            )

    # ========== ROW 3, COL 1: R² COMPARISON ==========
    r2_values = []
    r2_colors = []
    for model_idx, model_name in enumerate(model_names):
        stats_df = models_data[model_name].get("stats")
        if stats_df is not None and "rsq" in stats_df.columns:
            r2_values.append(stats_df["rsq"].iloc[0])
        else:
            r2_values.append(np.nan)
        r2_colors.append(colors[model_idx])

    fig.add_trace(
        go.Bar(
            x=model_names,
            y=r2_values,
            marker=dict(color=r2_colors),
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>",
        ),
        row=3,
        col=1,
    )

    # Add horizontal line at 0.8 (good R² threshold)
    fig.add_hline(
        y=0.8,
        line=dict(color="#27AE60", width=2, dash="dot"),
        annotation_text="Good (0.8)",
        row=3,
        col=1,
    )

    # ========== ROW 3, COL 2: RESIDUAL BOX PLOTS ==========
    for model_idx, model_name in enumerate(model_names):
        outputs = models_data[model_name].get("outputs")
        if outputs is not None and "residuals" in outputs.columns:
            residuals = outputs["residuals"].dropna()

            fig.add_trace(
                go.Box(
                    y=residuals,
                    name=model_name,
                    marker_color=colors[model_idx],
                    boxpoints="outliers",
                    showlegend=False,
                    hovertemplate=f"<b>{model_name}</b><br>%{{y:.2f}}<extra></extra>",
                ),
                row=3,
                col=2,
            )

    # ========== UPDATE LAYOUT ==========
    fig.update_xaxes(tickangle=45, row=1, col=2)
    fig.update_xaxes(tickangle=45, row=2, col=1)
    fig.update_yaxes(title_text="Error", row=1, col=1)
    fig.update_yaxes(title_text="Importance", row=1, col=2)
    fig.update_yaxes(title_text="Coefficient", row=2, col=1)
    fig.update_yaxes(title_text="R²", row=3, col=1)
    fig.update_yaxes(title_text="Residual", row=3, col=2)

    # Add zero line to coefficient plot
    fig.add_hline(y=0, line=dict(color="rgba(0,0,0,0.3)", width=1, dash="dash"), row=2, col=1)

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>", font=dict(size=20, color="#2C3E50"), x=0.5, xanchor="center"
        ),
        height=height,
        width=width,
        barmode="group",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
    )

    return fig


def plot_prediction_comparison(
    models_outputs: Dict[str, pd.DataFrame],
    date_col: Optional[str] = None,
    title: str = "Prediction Comparison",
    height: int = 500,
    show_actuals: bool = True,
) -> "go.Figure":
    """
    Compare predictions from multiple models over time or observations.

    Parameters
    ----------
    models_outputs : dict
        Dictionary mapping model_id → outputs DataFrame
        Each DataFrame should have: fitted (predictions), actuals (optional)
    date_col : str, optional
        Date column for x-axis (uses index if not provided)
    title : str
        Chart title
    height : int
        Chart height in pixels
    show_actuals : bool
        Whether to show actual values

    Returns
    -------
    plotly.graph_objects.Figure
        Line plot comparing predictions

    Examples
    --------
    >>> fig = plot_prediction_comparison({
    ...     'Linear': linear_outputs,
    ...     'RF': rf_outputs
    ... }, date_col='date')
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    fig = go.Figure()
    colors = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]

    # Add actuals if available and requested
    if show_actuals:
        first_model = list(models_outputs.keys())[0]
        first_output = models_outputs[first_model]

        if "actuals" in first_output.columns:
            x_vals = first_output[date_col] if date_col else first_output.index

            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=first_output["actuals"],
                    mode="lines",
                    line=dict(color="#2C3E50", width=2),
                    name="Actual",
                    hovertemplate="Actual: %{y:.2f}<extra></extra>",
                )
            )

    # Add predictions for each model
    for model_idx, (model_name, outputs_df) in enumerate(models_outputs.items()):
        if "fitted" not in outputs_df.columns:
            continue

        x_vals = outputs_df[date_col] if date_col else outputs_df.index

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=outputs_df["fitted"],
                mode="lines",
                line=dict(
                    color=colors[model_idx % len(colors)],
                    width=2,
                    dash="dot" if model_idx > 0 else "solid",
                ),
                name=f"{model_name} Pred",
                hovertemplate=f"{model_name}: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(title=date_col if date_col else "Observation", gridcolor="rgba(0,0,0,0.1)"),
        yaxis=dict(title="Value", gridcolor="rgba(0,0,0,0.1)"),
        height=height,
        hovermode="x unified",
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    return fig


def plot_model_ranking_table(
    models_stats: Dict[str, pd.DataFrame],
    metrics: Optional[List[str]] = None,
    title: str = "Model Ranking Summary",
    height: int = 400,
) -> "go.Figure":
    """
    Create a ranking table showing model performance across metrics.

    Parameters
    ----------
    models_stats : dict
        Dictionary mapping model_id → stats DataFrame
    metrics : list of str, optional
        Metrics to include (default: common regression metrics)
    title : str
        Table title
    height : int
        Chart height

    Returns
    -------
    plotly.graph_objects.Figure
        Table with rankings
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    if metrics is None:
        metrics = ["rmse", "mae", "rsq", "mape"]

    # Build ranking table
    model_names = list(models_stats.keys())
    table_data = {"Model": model_names}
    rankings = {"Model": model_names}

    # For each metric, get values and ranks
    for metric in metrics:
        values = []
        for model_name in model_names:
            stats_df = models_stats[model_name]
            if metric in stats_df.columns:
                values.append(stats_df[metric].iloc[0])
            else:
                values.append(np.nan)

        table_data[metric.upper()] = [f"{v:.4f}" if not np.isnan(v) else "N/A" for v in values]

        # Calculate ranks (lower is better for error metrics, higher for rsq)
        valid_indices = [i for i, v in enumerate(values) if not np.isnan(v)]
        if valid_indices:
            valid_values = [values[i] for i in valid_indices]
            if metric in ["rsq", "r2", "adj_rsq"]:
                sorted_indices = sorted(
                    range(len(valid_values)), key=lambda i: valid_values[i], reverse=True
                )
            else:
                sorted_indices = sorted(range(len(valid_values)), key=lambda i: valid_values[i])

            ranks = [0] * len(model_names)
            for rank, idx in enumerate(sorted_indices):
                ranks[valid_indices[idx]] = rank + 1

            rankings[f"{metric.upper()} Rank"] = ranks

    # Calculate overall rank (average of individual ranks)
    overall_ranks = []
    for i in range(len(model_names)):
        rank_sum = sum(
            rankings[f"{m.upper()} Rank"][i] for m in metrics if f"{m.upper()} Rank" in rankings
        )
        rank_count = sum(1 for m in metrics if f"{m.upper()} Rank" in rankings)
        overall_ranks.append(rank_sum / rank_count if rank_count > 0 else 0)

    table_data["Overall Rank"] = [f"{r:.1f}" for r in overall_ranks]

    # Create table
    headers = list(table_data.keys())
    cells = [table_data[h] for h in headers]

    # Color code based on overall rank
    min_rank = min(overall_ranks)
    row_colors = []
    for rank in overall_ranks:
        if rank == min_rank:
            row_colors.append("#D5F5E3")  # Best
        elif rank <= min_rank + 1:
            row_colors.append("#FCF3CF")  # Good
        else:
            row_colors.append("white")

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=[f"<b>{h}</b>" for h in headers],
                    fill_color="#2C3E50",
                    font=dict(color="white", size=12),
                    align="center",
                    height=35,
                ),
                cells=dict(
                    values=cells,
                    fill_color=[row_colors] * len(headers),
                    font=dict(size=11),
                    align="center",
                    height=30,
                ),
            )
        ]
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
    )

    return fig


def plot_feature_importance_heatmap(
    models_importance: Dict[str, pd.DataFrame],
    top_n: int = 15,
    title: str = "Feature Importance Across Models",
    height: int = 500,
) -> "go.Figure":
    """
    Create heatmap of feature importance across models.

    Parameters
    ----------
    models_importance : dict
        Dictionary mapping model_id → importance DataFrame
    top_n : int
        Number of top features to show
    title : str
        Chart title
    height : int
        Chart height

    Returns
    -------
    plotly.graph_objects.Figure
        Heatmap of importance values
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    model_names = list(models_importance.keys())

    # Get union of top features
    all_top_features = set()
    for importance_df in models_importance.values():
        all_top_features.update(importance_df.head(top_n)["feature"].tolist())

    # Calculate average importance for sorting
    feature_avg_importance = {}
    for feature in all_top_features:
        importances = []
        for importance_df in models_importance.values():
            row = importance_df[importance_df["feature"] == feature]
            if len(row) > 0:
                importances.append(row["importance"].iloc[0])
        if importances:
            feature_avg_importance[feature] = np.mean(importances)

    sorted_features = sorted(
        feature_avg_importance.keys(), key=lambda x: feature_avg_importance[x], reverse=True
    )[:top_n]

    # Build importance matrix
    importance_matrix = []
    for feature in sorted_features:
        row = []
        for model_name in model_names:
            importance_df = models_importance[model_name]
            feature_row = importance_df[importance_df["feature"] == feature]
            if len(feature_row) > 0:
                row.append(feature_row["importance"].iloc[0])
            else:
                row.append(0)
        importance_matrix.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=importance_matrix,
            x=model_names,
            y=sorted_features,
            colorscale="Blues",
            hovertemplate="<b>%{y}</b><br>Model: %{x}<br>Importance: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50")),
        xaxis=dict(title="Model"),
        yaxis=dict(title="Feature", autorange="reversed"),
        height=height,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return fig
