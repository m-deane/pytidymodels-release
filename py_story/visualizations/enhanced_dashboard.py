"""
Enhanced executive dashboard for model storytelling.

Creates comprehensive dashboards with model formula, performance metrics,
diagnostic summaries, and actionable insights for stakeholder presentations.
"""

from typing import Optional, Dict, List, TYPE_CHECKING, Any
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def create_enhanced_dashboard(
    importance_df: pd.DataFrame,
    pdp_dfs: Dict[str, pd.DataFrame],
    stats_df: pd.DataFrame,
    coefficients_df: Optional[pd.DataFrame] = None,
    causal_classification: Optional[pd.DataFrame] = None,
    outputs_df: Optional[pd.DataFrame] = None,
    formula: Optional[str] = None,
    model_name: str = "Model",
    title: str = "Model Analysis Dashboard",
    height: int = 1000,
    width: int = 1600,
) -> "go.Figure":
    """
    Create comprehensive executive dashboard with all key model insights.

    Layout (3 rows x 3 columns):
    - Row 1: Model Info | Top 3 Features | Performance Metrics
    - Row 2: Key Relationships (PDPs for top 3 features)
    - Row 3: Residual Diagnostics | Causal Summary | Actionable Insights

    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance from analyze_importance()
    pdp_dfs : dict
        Relationship DataFrames from analyze_relationships()
    stats_df : pd.DataFrame
        Statistics from extract_outputs()[2]
    coefficients_df : pd.DataFrame, optional
        Coefficients from extract_outputs()[1]
    causal_classification : pd.DataFrame, optional
        Causal classification from distinguish_causal_predictive()
    outputs_df : pd.DataFrame, optional
        Outputs from extract_outputs()[0] for residual diagnostics
    formula : str, optional
        Model formula string
    model_name : str
        Name of the model for display
    title : str
        Dashboard title
    height : int
        Dashboard height in pixels
    width : int
        Dashboard width in pixels

    Returns
    -------
    plotly.graph_objects.Figure
        Comprehensive interactive dashboard

    Examples
    --------
    >>> importance = story.analyze_importance(top_n=10)
    >>> pdps = story.analyze_relationships()
    >>> outputs, coefficients, stats = story.fit.extract_outputs()
    >>> classification = story.distinguish_causal_predictive()
    >>>
    >>> fig = create_enhanced_dashboard(
    ...     importance, pdps, stats, coefficients, classification, outputs,
    ...     formula="sales ~ temperature + promotion + day_of_week",
    ...     model_name="Linear Regression"
    ... )
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    # Create 3x3 subplot grid with mixed types
    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=(
            "Model Information",
            "Top Features",
            "Performance Metrics",
            "Relationship: Feature 1",
            "Relationship: Feature 2",
            "Relationship: Feature 3",
            "Residual Distribution",
            "Causal Evidence",
            "Key Insights",
        ),
        specs=[
            [{"type": "table"}, {"type": "bar"}, {"type": "table"}],
            [{"type": "scatter"}, {"type": "scatter"}, {"type": "scatter"}],
            [{"type": "histogram"}, {"type": "bar"}, {"type": "table"}],
        ],
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
        row_heights=[0.28, 0.38, 0.34],
    )

    # ========== ROW 1, COL 1: MODEL INFO TABLE ==========
    model_info = []
    model_info.append(["Model Type", model_name])

    if formula:
        # Truncate long formulas
        formula_display = formula if len(formula) < 50 else formula[:47] + "..."
        model_info.append(["Formula", formula_display])

    # Add key metrics
    if "rsq" in stats_df.columns:
        r2_val = stats_df["rsq"].iloc[0]
        model_info.append(["R²", f"{r2_val:.4f}"])
        model_info.append(["Var Explained", f"{r2_val*100:.1f}%"])

    if "n_obs" in stats_df.columns:
        n_obs = int(stats_df["n_obs"].iloc[0])
        model_info.append(["Observations", f"{n_obs:,}"])

    if coefficients_df is not None and len(coefficients_df) > 0:
        # Support both 'term' and 'variable' column names
        term_col = "term" if "term" in coefficients_df.columns else "variable"
        n_features = (
            len(coefficients_df) - 1
            if "Intercept" in coefficients_df[term_col].values
            else len(coefficients_df)
        )
        model_info.append(["# Features", str(n_features)])

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Property</b>", "<b>Value</b>"],
                fill_color="#2C3E50",
                font=dict(color="white", size=12),
                align="left",
                height=30,
            ),
            cells=dict(
                values=list(zip(*model_info)) if model_info else [[], []],
                fill_color=[["#ECF0F1", "white"] * len(model_info)],
                font=dict(size=11),
                align="left",
                height=25,
            ),
        ),
        row=1,
        col=1,
    )

    # ========== ROW 1, COL 2: TOP FEATURES BAR CHART ==========
    top_features = importance_df.head(6).sort_values("importance", ascending=True)

    color_map = {"critical": "#E74C3C", "moderate": "#F39C12", "minor": "#95A5A6"}
    colors = top_features["importance_category"].map(color_map).fillna("#95A5A6")

    fig.add_trace(
        go.Bar(
            x=top_features["importance"],
            y=top_features["feature"],
            orientation="h",
            marker=dict(color=colors.tolist()),
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    # ========== ROW 1, COL 3: PERFORMANCE METRICS TABLE ==========
    metrics_data = []

    if "rmse" in stats_df.columns:
        metrics_data.append(["RMSE", f"{stats_df['rmse'].iloc[0]:.4f}"])
    if "mae" in stats_df.columns:
        metrics_data.append(["MAE", f"{stats_df['mae'].iloc[0]:.4f}"])
    if "mape" in stats_df.columns:
        mape = stats_df["mape"].iloc[0]
        metrics_data.append(["MAPE", f"{mape:.2f}%"])
    if "rsq" in stats_df.columns:
        metrics_data.append(["R²", f"{stats_df['rsq'].iloc[0]:.4f}"])
    if "adj_rsq" in stats_df.columns:
        metrics_data.append(["Adj R²", f"{stats_df['adj_rsq'].iloc[0]:.4f}"])

    # Add diagnostic metrics if available
    if "durbin_watson" in stats_df.columns:
        dw = stats_df["durbin_watson"].iloc[0]
        dw_status = "OK" if 1.5 < dw < 2.5 else "Check"
        metrics_data.append(["Durbin-Watson", f"{dw:.3f} ({dw_status})"])

    if "shapiro_p" in stats_df.columns:
        sp = stats_df["shapiro_p"].iloc[0]
        norm_status = "Normal" if sp > 0.05 else "Non-normal"
        metrics_data.append(["Normality", norm_status])

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Metric</b>", "<b>Value</b>"],
                fill_color="#27AE60",
                font=dict(color="white", size=12),
                align="left",
                height=30,
            ),
            cells=dict(
                values=list(zip(*metrics_data)) if metrics_data else [[], []],
                fill_color=[["#ECF0F1", "white"] * len(metrics_data)],
                font=dict(size=11),
                align="left",
                height=25,
            ),
        ),
        row=1,
        col=3,
    )

    # ========== ROW 2: TOP 3 FEATURE RELATIONSHIPS ==========
    top_3_features = importance_df.head(3)["feature"].tolist()

    for idx, feature in enumerate(top_3_features):
        col = idx + 1

        if feature in pdp_dfs:
            df = pdp_dfs[feature]

            # Add confidence band if available
            if "effect_lower" in df.columns and "effect_upper" in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df["feature_value"],
                        y=df["effect_upper"],
                        mode="lines",
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=2,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=df["feature_value"],
                        y=df["effect_lower"],
                        mode="lines",
                        line=dict(width=0),
                        fill="tonexty",
                        fillcolor="rgba(52, 152, 219, 0.2)",
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=2,
                    col=col,
                )

            # Main line
            fig.add_trace(
                go.Scatter(
                    x=df["feature_value"],
                    y=df["effect"],
                    mode="lines",
                    line=dict(color="#3498DB", width=2),
                    name=feature,
                    showlegend=False,
                    hovertemplate=f"<b>{feature}</b><br>Value: %{{x:.2f}}<br>Effect: %{{y:.3f}}<extra></extra>",
                ),
                row=2,
                col=col,
            )

            # Update subplot title
            rel_type = (
                df["relationship_type"].iloc[0] if "relationship_type" in df.columns else "unknown"
            )
            fig.layout.annotations[3 + idx].text = f"{feature} ({rel_type})"

    # ========== ROW 3, COL 1: RESIDUAL HISTOGRAM ==========
    if outputs_df is not None and "residuals" in outputs_df.columns:
        residuals = outputs_df["residuals"].dropna()

        fig.add_trace(
            go.Histogram(
                x=residuals,
                nbinsx=30,
                marker=dict(color="rgba(52, 152, 219, 0.7)", line=dict(color="#2980B9", width=1)),
                showlegend=False,
                hovertemplate="Residual: %{x:.2f}<br>Count: %{y}<extra></extra>",
            ),
            row=3,
            col=1,
        )

        # Add vertical line at 0 - use try/except for compatibility with mixed subplot types
        try:
            fig.add_shape(
                type="line",
                x0=0,
                x1=0,
                y0=0,
                y1=1,
                yref=(
                    "y7 domain"
                    if hasattr(fig, "layout") and "yaxis7" in str(fig.layout)
                    else "paper"
                ),
                xref="x7" if hasattr(fig, "layout") and "xaxis7" in str(fig.layout) else "paper",
                line=dict(color="#E74C3C", width=2, dash="dash"),
            )
        except Exception:
            pass  # Skip vline if mixed subplot types cause issues

    # ========== ROW 3, COL 2: CAUSAL EVIDENCE BAR CHART ==========
    if causal_classification is not None:
        evidence_counts = causal_classification["causal_evidence"].value_counts()

        evidence_labels = []
        evidence_values = []
        evidence_colors = []

        color_map_causal = {
            "strong": "#27AE60",
            "moderate": "#F39C12",
            "weak": "#95A5A6",
            "none": "#E74C3C",
        }

        for level in ["strong", "moderate", "weak", "none"]:
            if level in evidence_counts.index:
                evidence_labels.append(level.capitalize())
                evidence_values.append(evidence_counts[level])
                evidence_colors.append(color_map_causal[level])

        fig.add_trace(
            go.Bar(
                x=evidence_labels,
                y=evidence_values,
                marker=dict(color=evidence_colors),
                showlegend=False,
                hovertemplate="<b>%{x} Evidence</b><br>Features: %{y}<extra></extra>",
            ),
            row=3,
            col=2,
        )

    # ========== ROW 3, COL 3: KEY INSIGHTS TABLE ==========
    insights = _generate_insights(
        importance_df, stats_df, coefficients_df, causal_classification, outputs_df
    )

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Key Insight</b>"],
                fill_color="#9B59B6",
                font=dict(color="white", size=12),
                align="left",
                height=30,
            ),
            cells=dict(
                values=[insights], fill_color="white", font=dict(size=10), align="left", height=40
            ),
        ),
        row=3,
        col=3,
    )

    # ========== UPDATE LAYOUT ==========
    fig.update_xaxes(title_text="Importance", row=1, col=2)

    for idx, feature in enumerate(top_3_features[:3]):
        fig.update_xaxes(
            title_text=feature, row=2, col=idx + 1, showgrid=True, gridcolor="rgba(0,0,0,0.1)"
        )
        fig.update_yaxes(
            title_text="Effect" if idx == 0 else "",
            row=2,
            col=idx + 1,
            showgrid=True,
            gridcolor="rgba(0,0,0,0.1)",
        )

    fig.update_xaxes(title_text="Residual", row=3, col=1)
    fig.update_yaxes(title_text="Count", row=3, col=1)
    fig.update_xaxes(title_text="Evidence Level", row=3, col=2)
    fig.update_yaxes(title_text="# Features", row=3, col=2)

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b><br><sub>{model_name}</sub>",
            font=dict(size=22, color="#2C3E50"),
            x=0.5,
            xanchor="center",
        ),
        height=height,
        width=width,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        hovermode="closest",
    )

    return fig


def _generate_insights(
    importance_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    coefficients_df: Optional[pd.DataFrame],
    causal_classification: Optional[pd.DataFrame],
    outputs_df: Optional[pd.DataFrame],
) -> List[str]:
    """Generate actionable insights from model analysis."""
    insights = []

    # Top feature insight
    if len(importance_df) > 0:
        top_feature = importance_df.iloc[0]["feature"]
        top_importance = importance_df.iloc[0]["importance"]
        insights.append(f"Top driver: {top_feature} ({top_importance:.1%} importance)")

    # Model fit insight
    if "rsq" in stats_df.columns:
        r2 = stats_df["rsq"].iloc[0]
        if r2 > 0.8:
            insights.append(f"Strong model fit (R²={r2:.3f})")
        elif r2 > 0.5:
            insights.append(f"Moderate fit (R²={r2:.3f})")
        else:
            insights.append(f"Weak fit (R²={r2:.3f}) - consider more features")

    # Causal insight
    if causal_classification is not None:
        strong_causal = (causal_classification["causal_evidence"] == "strong").sum()
        if strong_causal > 0:
            insights.append(f"{strong_causal} feature(s) with strong causal evidence")

    # Coefficient significance insight
    if coefficients_df is not None and "p_value" in coefficients_df.columns:
        sig_count = (coefficients_df["p_value"] < 0.05).sum()
        total = len(coefficients_df)
        if sig_count == total:
            insights.append("All coefficients statistically significant")
        elif sig_count < total * 0.5:
            insights.append(f"Only {sig_count}/{total} coefficients significant")

    # Residual insight
    if outputs_df is not None and "residuals" in outputs_df.columns:
        residuals = outputs_df["residuals"].dropna()
        skew = residuals.skew() if len(residuals) > 3 else 0
        if abs(skew) > 1:
            direction = "right" if skew > 0 else "left"
            insights.append(f"Residuals skewed {direction} - check assumptions")

    # Ensure we have at least some insights
    if len(insights) == 0:
        insights.append("Model analysis complete")
        insights.append("Review feature relationships")
        insights.append("Check residual diagnostics")

    return insights[:5]  # Limit to 5 insights


def create_stakeholder_summary(
    importance_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    model_name: str = "Model",
    target_name: str = "Target",
    recommendations: Optional[List[str]] = None,
    height: int = 600,
    width: int = 1000,
) -> "go.Figure":
    """
    Create non-technical stakeholder summary dashboard.

    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance from analyze_importance()
    stats_df : pd.DataFrame
        Statistics from extract_outputs()[2]
    model_name : str
        Name of the model
    target_name : str
        Name of the target variable
    recommendations : list of str, optional
        Business recommendations to display
    height : int
        Dashboard height
    width : int
        Dashboard width

    Returns
    -------
    plotly.graph_objects.Figure
        Stakeholder-friendly summary dashboard
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            f"What Drives {target_name}?",
            "Model Accuracy",
            "Key Findings",
            "Recommendations",
        ),
        specs=[[{"type": "bar"}, {"type": "indicator"}], [{"type": "table"}, {"type": "table"}]],
        vertical_spacing=0.15,
        horizontal_spacing=0.10,
    )

    # ========== TOP LEFT: SIMPLIFIED IMPORTANCE ==========
    top_5 = importance_df.head(5).sort_values("importance", ascending=True)

    # Convert to percentage for easier understanding
    total_importance = importance_df["importance"].sum()
    percentages = (top_5["importance"] / total_importance * 100).round(1)

    fig.add_trace(
        go.Bar(
            x=percentages,
            y=top_5["feature"],
            orientation="h",
            marker=dict(
                color=["#3498DB", "#2980B9", "#1F6AA5", "#1A5276", "#154360"][: len(top_5)]
            ),
            text=[f"{p:.1f}%" for p in percentages],
            textposition="outside",
            showlegend=False,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:.1f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # ========== TOP RIGHT: ACCURACY GAUGE ==========
    if "rsq" in stats_df.columns:
        r2 = stats_df["rsq"].iloc[0]
        accuracy_pct = r2 * 100
    else:
        accuracy_pct = 0

    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=accuracy_pct,
            number={"suffix": "%", "font": {"size": 40}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {
                    "color": (
                        "#27AE60"
                        if accuracy_pct > 70
                        else "#F39C12" if accuracy_pct > 50 else "#E74C3C"
                    )
                },
                "bgcolor": "white",
                "borderwidth": 2,
                "bordercolor": "#BDC3C7",
                "steps": [
                    {"range": [0, 50], "color": "#FADBD8"},
                    {"range": [50, 70], "color": "#FCF3CF"},
                    {"range": [70, 100], "color": "#D5F5E3"},
                ],
                "threshold": {
                    "line": {"color": "#2C3E50", "width": 4},
                    "thickness": 0.75,
                    "value": accuracy_pct,
                },
            },
            title={"text": "Prediction Accuracy", "font": {"size": 14}},
        ),
        row=1,
        col=2,
    )

    # ========== BOTTOM LEFT: KEY FINDINGS ==========
    findings = []

    # Top driver finding
    top_driver = importance_df.iloc[0]["feature"]
    top_pct = importance_df.iloc[0]["importance"] / total_importance * 100
    findings.append(f"{top_driver} is the #1 driver ({top_pct:.0f}% of impact)")

    # Model accuracy finding
    if "rsq" in stats_df.columns:
        r2 = stats_df["rsq"].iloc[0]
        if r2 > 0.8:
            findings.append(f"Model explains {r2*100:.0f}% of variation (excellent)")
        elif r2 > 0.6:
            findings.append(f"Model explains {r2*100:.0f}% of variation (good)")
        else:
            findings.append(f"Model explains {r2*100:.0f}% of variation (moderate)")

    # Error finding
    if "mape" in stats_df.columns:
        mape = stats_df["mape"].iloc[0]
        findings.append(f"Average prediction error: {mape:.1f}%")
    elif "mae" in stats_df.columns:
        mae = stats_df["mae"].iloc[0]
        findings.append(f"Average prediction error: {mae:.2f} units")

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Key Finding</b>"],
                fill_color="#3498DB",
                font=dict(color="white", size=13),
                align="left",
                height=35,
            ),
            cells=dict(
                values=[findings], fill_color="white", font=dict(size=12), align="left", height=35
            ),
        ),
        row=2,
        col=1,
    )

    # ========== BOTTOM RIGHT: RECOMMENDATIONS ==========
    if recommendations is None:
        recommendations = [
            f"Focus on optimizing {top_driver} for maximum impact",
            "Monitor model predictions vs actuals regularly",
            "Consider adding more data to improve accuracy",
        ]

    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Recommended Actions</b>"],
                fill_color="#27AE60",
                font=dict(color="white", size=13),
                align="left",
                height=35,
            ),
            cells=dict(
                values=[recommendations],
                fill_color="white",
                font=dict(size=12),
                align="left",
                height=35,
            ),
        ),
        row=2,
        col=2,
    )

    # ========== UPDATE LAYOUT ==========
    fig.update_xaxes(title_text="Contribution (%)", row=1, col=1)

    fig.update_layout(
        title=dict(
            text=f"<b>{model_name} Summary</b><br><sub>Understanding what drives {target_name}</sub>",
            font=dict(size=20, color="#2C3E50"),
            x=0.5,
            xanchor="center",
        ),
        height=height,
        width=width,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return fig


def create_diagnostic_report(
    outputs_df: pd.DataFrame,
    coefficients_df: Optional[pd.DataFrame] = None,
    stats_df: Optional[pd.DataFrame] = None,
    title: str = "Model Diagnostic Report",
    height: int = 800,
    width: int = 1200,
) -> "go.Figure":
    """
    Create comprehensive diagnostic report dashboard.

    Layout:
    - Row 1: Residuals vs Fitted | Q-Q Plot
    - Row 2: Residual Histogram | Scale-Location
    - Row 3: Diagnostic Tests Summary

    Parameters
    ----------
    outputs_df : pd.DataFrame
        Outputs from extract_outputs()[0] with residuals and fitted columns
    coefficients_df : pd.DataFrame, optional
        Coefficients for VIF analysis
    stats_df : pd.DataFrame, optional
        Statistics including diagnostic test results
    title : str
        Dashboard title
    height : int
        Dashboard height
    width : int
        Dashboard width

    Returns
    -------
    plotly.graph_objects.Figure
        Comprehensive diagnostic dashboard
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        from scipy import stats as scipy_stats
    except ImportError:
        raise ImportError("Plotly and scipy required. Install with: pip install plotly scipy")

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Residuals vs Fitted",
            "Q-Q Plot (Normality)",
            "Residual Distribution",
            "Scale-Location",
            "Diagnostic Tests",
            "VIF Analysis",
        ),
        specs=[
            [{"type": "scatter"}, {"type": "scatter"}],
            [{"type": "histogram"}, {"type": "scatter"}],
            [{"type": "table"}, {"type": "bar"}],
        ],
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
        row_heights=[0.35, 0.35, 0.30],
    )

    residuals = (
        outputs_df["residuals"].dropna() if "residuals" in outputs_df.columns else pd.Series([])
    )
    fitted = outputs_df["fitted"].dropna() if "fitted" in outputs_df.columns else pd.Series([])

    # ========== ROW 1, COL 1: RESIDUALS VS FITTED ==========
    if len(residuals) > 0 and len(fitted) > 0:
        # Align indices
        common_idx = residuals.index.intersection(fitted.index)
        res_aligned = residuals.loc[common_idx]
        fit_aligned = fitted.loc[common_idx]

        fig.add_trace(
            go.Scatter(
                x=fit_aligned,
                y=res_aligned,
                mode="markers",
                marker=dict(color="#3498DB", size=5, opacity=0.6),
                showlegend=False,
                hovertemplate="Fitted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

        # Add horizontal line at 0
        fig.add_hline(y=0, line=dict(color="#E74C3C", width=2, dash="dash"), row=1, col=1)

        # Add loess/lowess trend line approximation
        if len(res_aligned) > 10:
            sorted_idx = np.argsort(fit_aligned)
            window = max(len(fit_aligned) // 10, 5)
            smoothed = (
                pd.Series(res_aligned.values[sorted_idx]).rolling(window=window, center=True).mean()
            )

            fig.add_trace(
                go.Scatter(
                    x=fit_aligned.values[sorted_idx],
                    y=smoothed,
                    mode="lines",
                    line=dict(color="#27AE60", width=2),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    # ========== ROW 1, COL 2: Q-Q PLOT ==========
    if len(residuals) > 0:
        standardized = (residuals - residuals.mean()) / residuals.std()
        theoretical_quantiles = scipy_stats.norm.ppf(np.linspace(0.01, 0.99, len(standardized)))
        sample_quantiles = np.sort(standardized)

        fig.add_trace(
            go.Scatter(
                x=theoretical_quantiles,
                y=sample_quantiles,
                mode="markers",
                marker=dict(color="#3498DB", size=5),
                showlegend=False,
                hovertemplate="Theoretical: %{x:.2f}<br>Sample: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

        # Add reference line
        min_val = min(theoretical_quantiles.min(), sample_quantiles.min())
        max_val = max(theoretical_quantiles.max(), sample_quantiles.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                line=dict(color="#E74C3C", width=2, dash="dash"),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )

    # ========== ROW 2, COL 1: RESIDUAL HISTOGRAM ==========
    if len(residuals) > 0:
        fig.add_trace(
            go.Histogram(
                x=residuals,
                nbinsx=30,
                marker=dict(color="rgba(52, 152, 219, 0.7)", line=dict(color="#2980B9", width=1)),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

        # Add normal distribution overlay
        x_range = np.linspace(residuals.min(), residuals.max(), 100)
        y_normal = (
            scipy_stats.norm.pdf(x_range, residuals.mean(), residuals.std())
            * len(residuals)
            * (residuals.max() - residuals.min())
            / 30
        )

        fig.add_trace(
            go.Scatter(
                x=x_range,
                y=y_normal,
                mode="lines",
                line=dict(color="#E74C3C", width=2),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    # ========== ROW 2, COL 2: SCALE-LOCATION ==========
    if len(residuals) > 0 and len(fitted) > 0:
        common_idx = residuals.index.intersection(fitted.index)
        res_aligned = residuals.loc[common_idx]
        fit_aligned = fitted.loc[common_idx]

        sqrt_abs_residuals = np.sqrt(np.abs(res_aligned))

        fig.add_trace(
            go.Scatter(
                x=fit_aligned,
                y=sqrt_abs_residuals,
                mode="markers",
                marker=dict(color="#3498DB", size=5, opacity=0.6),
                showlegend=False,
                hovertemplate="Fitted: %{x:.2f}<br>√|Residual|: %{y:.2f}<extra></extra>",
            ),
            row=2,
            col=2,
        )

    # ========== ROW 3, COL 1: DIAGNOSTIC TESTS TABLE ==========
    test_results = []

    if len(residuals) > 3:
        # Shapiro-Wilk test
        if len(residuals) <= 5000:
            shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals)
            shapiro_status = "Pass" if shapiro_p > 0.05 else "Fail"
            test_results.append(["Shapiro-Wilk (Normality)", f"p={shapiro_p:.4f}", shapiro_status])

        # Skewness and Kurtosis
        skewness = residuals.skew()
        kurtosis = residuals.kurtosis()
        skew_status = "OK" if abs(skewness) < 1 else "Check"
        kurt_status = "OK" if abs(kurtosis) < 3 else "Check"
        test_results.append(["Skewness", f"{skewness:.3f}", skew_status])
        test_results.append(["Kurtosis", f"{kurtosis:.3f}", kurt_status])

    if stats_df is not None:
        if "durbin_watson" in stats_df.columns:
            dw = stats_df["durbin_watson"].iloc[0]
            dw_status = "OK" if 1.5 < dw < 2.5 else "Check"
            test_results.append(["Durbin-Watson (Autocorr)", f"{dw:.3f}", dw_status])

    if test_results:
        test_names, test_values, test_status = zip(*test_results)

        # Color code status
        status_colors = ["#27AE60" if s in ["Pass", "OK"] else "#E74C3C" for s in test_status]

        fig.add_trace(
            go.Table(
                header=dict(
                    values=["<b>Test</b>", "<b>Value</b>", "<b>Status</b>"],
                    fill_color="#2C3E50",
                    font=dict(color="white", size=11),
                    align="left",
                    height=28,
                ),
                cells=dict(
                    values=[test_names, test_values, test_status],
                    fill_color=[
                        "white",
                        "white",
                        [["#D5F5E3" if s in ["Pass", "OK"] else "#FADBD8" for s in test_status]],
                    ],
                    font=dict(size=10),
                    align="left",
                    height=25,
                ),
            ),
            row=3,
            col=1,
        )

    # ========== ROW 3, COL 2: VIF ANALYSIS ==========
    if coefficients_df is not None and "vif" in coefficients_df.columns:
        # Support both 'term' and 'variable' column names
        term_col = "term" if "term" in coefficients_df.columns else "variable"
        vif_df = coefficients_df[coefficients_df[term_col] != "Intercept"].copy()
        vif_df = vif_df.sort_values("vif", ascending=True).tail(8)

        colors = ["#27AE60" if v < 5 else "#F39C12" if v < 10 else "#E74C3C" for v in vif_df["vif"]]

        fig.add_trace(
            go.Bar(
                x=vif_df["vif"],
                y=vif_df[term_col],
                orientation="h",
                marker=dict(color=colors),
                showlegend=False,
                hovertemplate="<b>%{y}</b><br>VIF: %{x:.2f}<extra></extra>",
            ),
            row=3,
            col=2,
        )

        # Add threshold lines - use try/except for compatibility with mixed subplot types
        try:
            fig.add_shape(
                type="line",
                x0=5,
                x1=5,
                y0=0,
                y1=1,
                yref="y6 domain",
                xref="x6",
                line=dict(color="#F39C12", width=2, dash="dot"),
            )
            fig.add_shape(
                type="line",
                x0=10,
                x1=10,
                y0=0,
                y1=1,
                yref="y6 domain",
                xref="x6",
                line=dict(color="#E74C3C", width=2, dash="dot"),
            )
        except Exception:
            pass  # Skip vlines if mixed subplot types cause issues

    # ========== UPDATE AXES ==========
    fig.update_xaxes(title_text="Fitted Values", row=1, col=1)
    fig.update_yaxes(title_text="Residuals", row=1, col=1)
    fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2)
    fig.update_yaxes(title_text="Sample Quantiles", row=1, col=2)
    fig.update_xaxes(title_text="Residuals", row=2, col=1)
    fig.update_yaxes(title_text="Frequency", row=2, col=1)
    fig.update_xaxes(title_text="Fitted Values", row=2, col=2)
    fig.update_yaxes(title_text="√|Residuals|", row=2, col=2)
    fig.update_xaxes(title_text="VIF Score", row=3, col=2)

    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>", font=dict(size=20, color="#2C3E50"), x=0.5, xanchor="center"
        ),
        height=height,
        width=width,
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
    )

    return fig
