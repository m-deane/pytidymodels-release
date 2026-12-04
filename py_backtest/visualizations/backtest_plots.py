"""
Visualization functions for backtesting results.

Provides interactive Plotly-based plotting for analyzing backtest performance including:
- Accuracy over time/vintages
- Forecast horizon degradation
- Vintage drift analysis
- Data revision impact
"""

from typing import Optional, List
import pandas as pd
import numpy as np
import warnings

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


# Color palette for consistent styling (emerald dark theme)
COLORS = [
    "#10b981",  # Emerald-500
    "#ef4444",  # Red-500
    "#f59e0b",  # Amber-500
    "#8b5cf6",  # Violet-500
    "#3b82f6",  # Blue-500
    "#ec4899",  # Pink-500
    "#06b6d4",  # Cyan-500
    "#f97316",  # Orange-500
    "#a855f7",  # Purple-500
    "#14b8a6",  # Teal-500
]


def _apply_plot_theme(fig, theme):
    """Style a figure with the canonical theme in ``py_visualize.themes``.

    Imported on use, so building a ``VintageCV`` does not load the theme
    module until a figure is drawn.
    """
    from py_visualize.themes import apply_theme

    return apply_theme(fig, theme)


def plot_accuracy_over_time(
    backtest_results,
    metric: str = "rmse",
    by_workflow: bool = True,
    workflows: Optional[List[str]] = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot metric performance over time/vintages (interactive Plotly).

    Shows how model accuracy evolves across different backtest vintages,
    helping identify temporal stability and regime changes.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        by_workflow: If True, separate lines per workflow; if False, aggregate
        workflows: List of workflow IDs to plot (default None = all workflows)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_accuracy_over_time(results, metric="rmse", by_workflow=True)
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Collect metrics
    metrics_df = backtest_results.collect_metrics(by_vintage=True, summarize=False)

    # Filter to requested metric
    metric_data = metrics_df[metrics_df["metric"] == metric].copy()

    if len(metric_data) == 0:
        available = metrics_df["metric"].unique()
        raise ValueError(
            f"Metric '{metric}' not found in results. " f"Available metrics: {', '.join(available)}"
        )

    # Filter to requested workflows
    if workflows is not None:
        metric_data = metric_data[metric_data["wflow_id"].isin(workflows)]
        if len(metric_data) == 0:
            raise ValueError(f"No data found for workflows: {workflows}")

    # Create figure
    fig = go.Figure()

    if by_workflow:
        # Plot separate line per workflow
        workflow_ids = metric_data["wflow_id"].unique()

        for i, wflow_id in enumerate(workflow_ids):
            wf_data = metric_data[metric_data["wflow_id"] == wflow_id].sort_values("vintage_date")
            color = COLORS[i % len(COLORS)]

            fig.add_trace(
                go.Scatter(
                    x=wf_data["vintage_date"],
                    y=wf_data["value"],
                    mode="lines+markers",
                    name=wflow_id,
                    line=dict(color=color, width=2),
                    marker=dict(size=8, color=color),
                    hovertemplate=f"{wflow_id}<br>Date: %{{x}}<br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
                )
            )
    else:
        # Aggregate across workflows
        agg_data = metric_data.groupby("vintage_date")["value"].agg(["mean", "std"]).reset_index()

        # Plot mean
        fig.add_trace(
            go.Scatter(
                x=agg_data["vintage_date"],
                y=agg_data["mean"],
                mode="lines+markers",
                name=f"Mean {metric.upper()}",
                line=dict(color=COLORS[0], width=2),
                marker=dict(size=8),
                hovertemplate=f"Date: %{{x}}<br>Mean: %{{y:.4f}}<extra></extra>",
            )
        )

        # Add confidence band (±1 std)
        fig.add_trace(
            go.Scatter(
                x=pd.concat([agg_data["vintage_date"], agg_data["vintage_date"][::-1]]),
                y=pd.concat(
                    [agg_data["mean"] + agg_data["std"], (agg_data["mean"] - agg_data["std"])[::-1]]
                ),
                fill="toself",
                fillcolor=f"rgba(31, 119, 180, 0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                name="±1 Std Dev",
                hoverinfo="skip",
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(text=f"Backtest Accuracy Over Time ({metric.upper()})", font=dict(size=16)),
        xaxis_title="Vintage Date",
        yaxis_title=metric.upper(),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_horizon_comparison(
    backtest_results,
    metric: str = "rmse",
    workflows: Optional[List[str]] = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot forecast horizon degradation (interactive Plotly).

    Shows how model accuracy changes with different forecast horizons,
    helping understand short-term vs long-term forecast quality.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        workflows: List of workflow IDs to plot (default None = all workflows)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_horizon_comparison(results, metric="rmse")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Analyze forecast horizon
    horizon_data = backtest_results.analyze_forecast_horizon(metric=metric)

    # Filter to requested workflows
    if workflows is not None:
        horizon_data = horizon_data[horizon_data["wflow_id"].isin(workflows)]
        if len(horizon_data) == 0:
            raise ValueError(f"No data found for workflows: {workflows}")

    # Convert horizon to numeric (days) for plotting
    horizon_data = horizon_data.copy()
    horizon_data["horizon_days"] = horizon_data["horizon"].apply(
        lambda x: x.total_seconds() / 86400 if hasattr(x, "total_seconds") else x
    )

    # Create figure
    fig = go.Figure()

    workflow_ids = horizon_data["wflow_id"].unique()

    if len(workflow_ids) == 1:
        # Single workflow - use bar chart
        wf_data = horizon_data[horizon_data["wflow_id"] == workflow_ids[0]].sort_values(
            "horizon_days"
        )

        fig.add_trace(
            go.Bar(
                x=wf_data["horizon_days"],
                y=wf_data[metric],
                name=workflow_ids[0],
                marker_color=COLORS[0],
                opacity=0.7,
                hovertemplate=f"Horizon: %{{x}} days<br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
            )
        )

        title_text = f"Forecast Horizon Comparison - {workflow_ids[0]}"
    else:
        # Multiple workflows - use line plot
        for i, wflow_id in enumerate(workflow_ids):
            wf_data = horizon_data[horizon_data["wflow_id"] == wflow_id].sort_values("horizon_days")
            color = COLORS[i % len(COLORS)]

            fig.add_trace(
                go.Scatter(
                    x=wf_data["horizon_days"],
                    y=wf_data[metric],
                    mode="lines+markers",
                    name=wflow_id,
                    line=dict(color=color, width=2),
                    marker=dict(size=8, color=color),
                    hovertemplate=f"{wflow_id}<br>Horizon: %{{x}} days<br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
                )
            )

        title_text = f"Forecast Horizon Comparison ({metric.upper()})"

    # Update layout
    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16)),
        xaxis_title="Forecast Horizon (days)",
        yaxis_title=metric.upper(),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_horizon_error_timeline(
    backtest_results,
    metric: str = "rmse",
    workflow: str = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot error metric over time for each forecast horizon.

    Shows how forecast accuracy at each horizon changes across vintages,
    helping identify whether certain horizons degrade over time.

    Computes per-vintage, per-horizon metrics directly from predictions
    (requires at least 2 observations per group).

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        workflow: Workflow ID to plot. If None, uses the first workflow found.
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric or workflow not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_horizon_error_timeline(results, metric="rmse", workflow="prep_1_linear_reg_1")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Get raw predictions with horizon labels
    preds = backtest_results.collect_predictions_by_horizon(zero_based=False)

    if preds.empty:
        raise ValueError("No predictions available for horizon timeline.")

    # Select workflow
    if workflow is None:
        workflow = preds["wflow_id"].iloc[0]

    wf_preds = preds[preds["wflow_id"] == workflow]

    if len(wf_preds) == 0:
        available = preds["wflow_id"].unique()
        raise ValueError(
            f"Workflow '{workflow}' not found. " f"Available workflows: {', '.join(available)}"
        )

    # Import the metric function
    from py_yardstick import rmse, mae, mape

    metric_fns = {"rmse": rmse, "mae": mae, "mape": mape}
    metric_fn = metric_fns.get(metric)
    if metric_fn is None:
        raise ValueError(f"Metric '{metric}' not supported. Available: {list(metric_fns.keys())}")

    # Compute per-vintage, per-horizon error from raw predictions
    timeline_rows = []
    for (vintage_date, horizon), group in wf_preds.groupby(["vintage_date", "relative_horizon"]):
        if len(group) < 1:
            continue
        try:
            result = metric_fn(group["actual"], group[".pred"])
            timeline_rows.append(
                {
                    "vintage_date": vintage_date,
                    "relative_horizon": horizon,
                    "value": result["value"].iloc[0],
                }
            )
        except Exception:
            continue

    if not timeline_rows:
        raise ValueError("No horizon metrics could be computed (insufficient data per group).")

    timeline_df = pd.DataFrame(timeline_rows)

    # Create figure
    fig = go.Figure()

    horizons = sorted(
        timeline_df["relative_horizon"].unique(),
        key=lambda h: int(h.split("M")[0]),
    )

    for i, horizon in enumerate(horizons):
        h_data = timeline_df[timeline_df["relative_horizon"] == horizon].sort_values("vintage_date")
        color = COLORS[i % len(COLORS)]

        fig.add_trace(
            go.Scatter(
                x=h_data["vintage_date"],
                y=h_data["value"],
                mode="lines+markers",
                name=str(horizon),
                line=dict(color=color, width=2),
                marker=dict(size=8, color=color),
                hovertemplate=f"{horizon}<br>Date: %{{x}}<br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(text=f"Error by Forecast Horizon Over Time — {workflow}", font=dict(size=16)),
        xaxis_title="Vintage Date",
        yaxis_title=metric.upper(),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_horizon_model_comparison(
    backtest_results,
    metric: str = "rmse",
    workflows: list = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    plot_type: str = "bar",
    **kwargs,
) -> "go.Figure":
    """
    Compare models across forecast horizons.

    Shows model performance at each horizon using bar charts or box plots,
    enabling comparison of which models degrade more at longer horizons.

    For bar mode, shows the aggregated metric value per workflow per horizon.
    For box mode, computes per-vintage metrics and shows their distribution.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        workflows: List of workflow IDs to compare. If None, uses all workflows.
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        plot_type: "bar" for grouped bars, "box" for box plots
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_horizon_model_comparison(results, metric="rmse", plot_type="bar")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Get aggregated horizon metrics (wflow_id, relative_horizon, metric, value)
    horizon_metrics = backtest_results.compute_horizon_metrics(zero_based=False)

    if horizon_metrics.empty:
        raise ValueError("No horizon metrics available.")

    # Filter to requested metric
    metric_data = horizon_metrics[horizon_metrics["metric"] == metric].copy()

    if len(metric_data) == 0:
        available = horizon_metrics["metric"].unique()
        raise ValueError(
            f"Metric '{metric}' not found in results. " f"Available metrics: {', '.join(available)}"
        )

    # Filter to requested workflows
    if workflows is not None:
        metric_data = metric_data[metric_data["wflow_id"].isin(workflows)]
        if len(metric_data) == 0:
            raise ValueError(f"No data found for workflows: {workflows}")

    # Create figure
    fig = go.Figure()

    workflow_ids = sorted(metric_data["wflow_id"].unique())
    horizons = sorted(
        metric_data["relative_horizon"].unique(),
        key=lambda h: int(h.split("M")[0]),
    )

    if plot_type == "bar":
        # Use the aggregated values directly (one per wflow_id / horizon)
        for i, wflow_id in enumerate(workflow_ids):
            wf_data = metric_data[metric_data["wflow_id"] == wflow_id]
            # Sort by horizon order (membership must be checked against the
            # horizon column, not the pre-set_index integer index)
            present = set(wf_data["relative_horizon"])
            wf_data = (
                wf_data.set_index("relative_horizon")
                .reindex([h for h in horizons if h in present])
                .reset_index()
            )
            color = COLORS[i % len(COLORS)]

            fig.add_trace(
                go.Bar(
                    x=wf_data["relative_horizon"],
                    y=wf_data["value"],
                    name=wflow_id,
                    marker_color=color,
                    hovertemplate=f"{wflow_id}<br>Horizon: %{{x}}<br>"
                    f"{metric.upper()}: %{{y:.4f}}<extra></extra>",
                )
            )

        fig.update_layout(barmode="group")

    elif plot_type == "box":
        # For box plots, compute per-vintage metrics from raw predictions
        from py_yardstick import rmse as _rmse, mae as _mae, mape as _mape

        metric_fns = {"rmse": _rmse, "mae": _mae, "mape": _mape}
        metric_fn = metric_fns.get(metric)
        if metric_fn is None:
            raise ValueError(
                f"Metric '{metric}' not supported for box plots. Available: {list(metric_fns.keys())}"
            )

        preds = backtest_results.collect_predictions_by_horizon(zero_based=False)
        if workflows is not None:
            preds = preds[preds["wflow_id"].isin(workflows)]

        # Compute per-vintage, per-horizon, per-workflow error
        box_rows = []
        for (wflow_id, vintage_date, horizon), group in preds.groupby(
            ["wflow_id", "vintage_date", "relative_horizon"]
        ):
            if len(group) < 1:
                continue
            try:
                result = metric_fn(group["actual"], group[".pred"])
                box_rows.append(
                    {
                        "wflow_id": wflow_id,
                        "relative_horizon": horizon,
                        "value": result["value"].iloc[0],
                    }
                )
            except Exception:
                continue

        if not box_rows:
            raise ValueError("No per-vintage horizon metrics could be computed.")

        box_df = pd.DataFrame(box_rows)

        for i, wflow_id in enumerate(workflow_ids):
            wf_data = box_df[box_df["wflow_id"] == wflow_id]
            color = COLORS[i % len(COLORS)]

            fig.add_trace(
                go.Box(
                    x=wf_data["relative_horizon"],
                    y=wf_data["value"],
                    name=wflow_id,
                    marker_color=color,
                    line_color=color,
                    boxmean=True,
                )
            )

        fig.update_layout(boxmode="group")

    else:
        raise ValueError(f"plot_type must be 'bar' or 'box', got '{plot_type}'")

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Model Comparison by Forecast Horizon ({metric.upper()})", font=dict(size=16)
        ),
        xaxis_title="Forecast Horizon",
        yaxis_title=metric.upper(),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_vintage_drift(
    backtest_results,
    metric: str = "rmse",
    workflows: Optional[List[str]] = None,
    show: bool = False,
    height: int = 600,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot vintage drift analysis (interactive Plotly).

    Shows how model accuracy changes over vintages relative to the first vintage,
    helping identify model degradation and regime changes.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        workflows: List of workflow IDs to plot (default None = all workflows)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_vintage_drift(results, metric="rmse")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Analyze vintage drift
    drift_data = backtest_results.analyze_vintage_drift(metric=metric)

    # Filter to requested workflows
    if workflows is not None:
        drift_data = drift_data[drift_data["wflow_id"].isin(workflows)]
        if len(drift_data) == 0:
            raise ValueError(f"No data found for workflows: {workflows}")

    # Create subplot figure
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("Absolute Values", "Relative Drift (%)"),
    )

    workflow_ids = drift_data["wflow_id"].unique()

    # Top plot: Absolute metric values
    for i, wflow_id in enumerate(workflow_ids):
        wf_data = drift_data[drift_data["wflow_id"] == wflow_id].sort_values("vintage_date")
        color = COLORS[i % len(COLORS)]

        fig.add_trace(
            go.Scatter(
                x=wf_data["vintage_date"],
                y=wf_data["metric_value"],
                mode="lines+markers",
                name=wflow_id,
                line=dict(color=color, width=2),
                marker=dict(size=6, color=color),
                hovertemplate=f"{wflow_id}<br>Date: %{{x}}<br>{metric.upper()}: %{{y:.4f}}<extra></extra>",
                legendgroup=wflow_id,
            ),
            row=1,
            col=1,
        )

    # Bottom plot: Drift from start (percentage)
    for i, wflow_id in enumerate(workflow_ids):
        wf_data = drift_data[drift_data["wflow_id"] == wflow_id].sort_values("vintage_date")
        color = COLORS[i % len(COLORS)]

        fig.add_trace(
            go.Scatter(
                x=wf_data["vintage_date"],
                y=wf_data["drift_pct"],
                mode="lines+markers",
                name=wflow_id,
                line=dict(color=color, width=2),
                marker=dict(size=6, symbol="square", color=color),
                hovertemplate=f"{wflow_id}<br>Date: %{{x}}<br>Drift: %{{y:.2f}}%<extra></extra>",
                legendgroup=wflow_id,
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # Add horizontal line at 0% in bottom plot
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=2, col=1)

    # Update layout
    fig.update_layout(
        title=dict(text=f"Vintage Drift Analysis ({metric.upper()})", font=dict(size=16)),
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Update axes
    fig.update_xaxes(title_text="Vintage Date", row=2, col=1)
    fig.update_yaxes(title_text=metric.upper(), row=1, col=1)
    fig.update_yaxes(title_text="Drift (%)", row=2, col=1)

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_revision_impact(
    backtest_results,
    metric: str = "rmse",
    workflows: Optional[List[str]] = None,
    vintage_vs_final_data: Optional[pd.DataFrame] = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot data revision impact on predictions (interactive Plotly).

    Compares model performance using vintage (point-in-time) data vs final
    revised data, showing how much data revisions affect forecast accuracy.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Which metric to plot (rmse, mae, etc.)
        workflows: List of workflow IDs to plot (default None = all workflows)
        vintage_vs_final_data: Optional DataFrame with vintage vs final metrics
            If None, uses compare_vintage_vs_final() method
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Raises:
        ValueError: If metric not found in results

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_revision_impact(results, metric="rmse")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Get vintage vs final comparison
    if vintage_vs_final_data is None:
        comparison_data = backtest_results.compare_vintage_vs_final(metric=metric)
    else:
        comparison_data = vintage_vs_final_data.copy()

    # Filter to requested workflows
    if workflows is not None:
        comparison_data = comparison_data[comparison_data["wflow_id"].isin(workflows)]
        if len(comparison_data) == 0:
            raise ValueError(f"No data found for workflows: {workflows}")

    # Check if we have final data
    has_final_data = not comparison_data[f"final_{metric}"].isna().all()

    # Create figure
    fig = go.Figure()

    if has_final_data:
        workflow_ids = comparison_data["wflow_id"].unique()

        # Scatter plot comparing vintage vs final
        for i, wflow_id in enumerate(workflow_ids):
            wf_data = comparison_data[comparison_data["wflow_id"] == wflow_id]
            color = COLORS[i % len(COLORS)]

            fig.add_trace(
                go.Scatter(
                    x=wf_data[f"vintage_{metric}"],
                    y=wf_data[f"final_{metric}"],
                    mode="markers",
                    name=wflow_id,
                    marker=dict(
                        size=12, color=color, opacity=0.7, line=dict(width=1, color="black")
                    ),
                    hovertemplate=f"{wflow_id}<br>Vintage: %{{x:.4f}}<br>Final: %{{y:.4f}}<extra></extra>",
                )
            )

        # Add diagonal line (y=x)
        min_val = min(
            comparison_data[f"vintage_{metric}"].min(), comparison_data[f"final_{metric}"].min()
        )
        max_val = max(
            comparison_data[f"vintage_{metric}"].max(), comparison_data[f"final_{metric}"].max()
        )

        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                name="y=x (No Revision Impact)",
                line=dict(color="black", dash="dash", width=2),
                hoverinfo="skip",
            )
        )

        # Calculate mean revision impact
        mean_diff = (
            comparison_data[f"final_{metric}"] - comparison_data[f"vintage_{metric}"]
        ).mean()

        # Add annotation
        fig.add_annotation(
            x=0.05,
            y=0.95,
            xref="paper",
            yref="paper",
            text=f"Mean Revision Impact: {mean_diff:.4f}",
            showarrow=False,
            font=dict(size=12),
            bgcolor="rgba(255, 255, 224, 0.8)",
            bordercolor="black",
            borderwidth=1,
        )

        title_text = "Data Revision Impact on Forecast Accuracy"
        xaxis_title = f"Vintage {metric.upper()}"
        yaxis_title = f"Final {metric.upper()}"
    else:
        # No final data available - show message
        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Final data metrics not available.<br><br>"
            "To visualize revision impact:<br>"
            "1. Compute metrics on final (fully revised) data<br>"
            "2. Pass as vintage_vs_final_data parameter",
            showarrow=False,
            font=dict(size=14),
            bgcolor="rgba(255, 255, 224, 0.9)",
            bordercolor="black",
            borderwidth=1,
        )

        title_text = "Data Revision Impact - No Final Data Available"
        xaxis_title = ""
        yaxis_title = ""

    # Update layout
    fig.update_layout(
        title=dict(text=title_text, font=dict(size=16)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_residual_diagnostics(
    backtest_results,
    workflow: str,
    vintage_date: Optional[pd.Timestamp] = None,
    show: bool = False,
    height: int = 700,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot residual diagnostics (4-panel) for backtest results.

    Shows diagnostic plots to assess forecast quality:
    - Histogram of residuals
    - Q-Q plot (residuals vs theoretical normal)
    - ACF plot (autocorrelation of residuals)
    - Residuals vs fitted values

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        workflow: Workflow ID to analyze
        vintage_date: Optional specific vintage to analyze (default: all)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_residual_diagnostics(results, "prep_1_linear_reg_1")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults
    from scipy import stats

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Collect predictions
    preds = backtest_results.collect_predictions(vintage_date=vintage_date)
    preds = preds[preds["wflow_id"] == workflow]

    if len(preds) == 0:
        raise ValueError(f"No predictions found for workflow '{workflow}'")

    # Find actual column
    actual_col = None
    for col in ["actual", ".outcome", "y"]:
        if col in preds.columns:
            actual_col = col
            break

    if actual_col is None or ".pred" not in preds.columns:
        raise ValueError("Cannot compute residuals: missing actual or prediction columns")

    # Compute residuals
    residuals = preds[actual_col] - preds[".pred"]
    fitted = preds[".pred"]

    # Create 2x2 subplot
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Residual Distribution",
            "Q-Q Plot (Normal)",
            "Autocorrelation Function",
            "Residuals vs Fitted",
        ),
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    # 1. Histogram of residuals
    fig.add_trace(
        go.Histogram(
            x=residuals,
            nbinsx=30,
            name="Residuals",
            marker_color=COLORS[0],
            opacity=0.7,
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Add normal distribution overlay
    x_norm = np.linspace(residuals.min(), residuals.max(), 100)
    y_norm = stats.norm.pdf(x_norm, residuals.mean(), residuals.std())
    y_norm = y_norm * len(residuals) * (residuals.max() - residuals.min()) / 30

    fig.add_trace(
        go.Scatter(
            x=x_norm,
            y=y_norm,
            mode="lines",
            name="Normal",
            line=dict(color="red", dash="dash", width=2),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # 2. Q-Q Plot
    sorted_residuals = np.sort(residuals)
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.01, 0.99, len(sorted_residuals)))

    fig.add_trace(
        go.Scatter(
            x=theoretical_quantiles,
            y=sorted_residuals,
            mode="markers",
            marker=dict(size=5, color=COLORS[0]),
            name="Residuals",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    # Add diagonal reference line
    min_val = min(theoretical_quantiles.min(), sorted_residuals.min())
    max_val = max(theoretical_quantiles.max(), sorted_residuals.max())
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[
                min_val * residuals.std() + residuals.mean(),
                max_val * residuals.std() + residuals.mean(),
            ],
            mode="lines",
            line=dict(color="red", dash="dash", width=2),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    # 3. ACF Plot
    n = len(residuals)
    max_lag = min(40, n - 1)
    acf_values = []

    for lag in range(max_lag + 1):
        if lag == 0:
            acf_values.append(1.0)
        else:
            acf_values.append(np.corrcoef(residuals[:-lag], residuals[lag:])[0, 1])

    # Confidence bounds (95%)
    conf_bound = 1.96 / np.sqrt(n)

    fig.add_trace(
        go.Bar(
            x=list(range(max_lag + 1)),
            y=acf_values,
            marker_color=COLORS[0],
            name="ACF",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.add_hline(y=conf_bound, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1)
    fig.add_hline(y=-conf_bound, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1)
    fig.add_hline(y=0, line_color="black", opacity=0.3, row=2, col=1)

    # 4. Residuals vs Fitted
    fig.add_trace(
        go.Scatter(
            x=fitted,
            y=residuals,
            mode="markers",
            marker=dict(size=5, color=COLORS[0], opacity=0.6),
            name="Residuals",
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.7, row=2, col=2)

    # Add lowess smoother (approximated with moving average)
    sorted_idx = np.argsort(fitted)
    window = max(10, len(fitted) // 20)
    smoothed = (
        pd.Series(residuals.values[sorted_idx])
        .rolling(window=window, center=True, min_periods=1)
        .mean()
    )

    fig.add_trace(
        go.Scatter(
            x=fitted.values[sorted_idx],
            y=smoothed,
            mode="lines",
            line=dict(color="orange", width=2),
            name="Trend",
            showlegend=False,
        ),
        row=2,
        col=2,
    )

    # Update layout
    fig.update_layout(
        title=dict(text=f"Residual Diagnostics - {workflow}", font=dict(size=16)), height=height
    )

    # Update axes
    fig.update_xaxes(title_text="Residual", row=1, col=1)
    fig.update_yaxes(title_text="Count", row=1, col=1)
    fig.update_xaxes(title_text="Theoretical Quantiles", row=1, col=2)
    fig.update_yaxes(title_text="Sample Quantiles", row=1, col=2)
    fig.update_xaxes(title_text="Lag", row=2, col=1)
    fig.update_yaxes(title_text="Autocorrelation", row=2, col=1)
    fig.update_xaxes(title_text="Fitted Values", row=2, col=2)
    fig.update_yaxes(title_text="Residuals", row=2, col=2)

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Add summary statistics annotation
    shapiro_stat, shapiro_p = stats.shapiro(residuals[: min(5000, len(residuals))])
    normality_text = "Normal" if shapiro_p > 0.05 else "Non-normal"

    fig.add_annotation(
        x=0.02,
        y=0.98,
        xref="paper",
        yref="paper",
        text=f"Mean: {residuals.mean():.4f}<br>"
        f"Std: {residuals.std():.4f}<br>"
        f"Shapiro p: {shapiro_p:.4f} ({normality_text})",
        showarrow=False,
        font=dict(size=10),
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="black",
        borderwidth=1,
        align="left",
    )

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


# Datetime columns describing *when a forecast was made*, not the observation
# it refers to. Never auto-selected as a plot's observation-date axis.
_VINTAGE_DATE_COLS = frozenset({"vintage_date", "as_of_date", "as_of", "asof", "vintage"})


def _resolve_observation_date_col(backtest_results, preds: pd.DataFrame) -> Optional[str]:
    """Return the observation-date column of a predictions frame, or None.

    Prefers ``backtest_results.date_col`` (set from ``VintageCV.date_col`` by
    ``fit_backtests``) when that column is present; otherwise falls back to the
    first datetime column that is not a vintage / as-of column.
    """
    configured = getattr(backtest_results, "date_col", None)
    if isinstance(configured, str) and configured in preds.columns:
        return configured
    for col in preds.columns:
        if str(col).lower() in _VINTAGE_DATE_COLS:
            continue
        if pd.api.types.is_datetime64_any_dtype(preds[col]):
            return col
    return None


def plot_forecast_vs_actual(
    backtest_results,
    workflow: str,
    vintage_date: Optional[pd.Timestamp] = None,
    date_column: Optional[str] = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    *,
    date_col: Optional[str] = None,
    **kwargs,
) -> "go.Figure":
    """
    Plot forecast vs actual time series.

    Shows predicted values against actual outcomes over time.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        workflow: Workflow ID to plot
        vintage_date: Optional specific vintage to plot (default: all)
        date_column: Observation-date column for the x-axis. When None, uses
            ``backtest_results.date_col`` (the ``VintageCV`` date column) if
            that column is in the predictions; otherwise the first datetime
            column other than ``vintage_date`` / as-of columns. When no
            observation date is found, the x-axis is the observation index
            (vintage dates are never used as the x-axis).
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        date_col: Deprecated alias for ``date_column``. Emits
            :class:`DeprecationWarning` when used.
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_forecast_vs_actual(results, "prep_1_linear_reg_1")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults
    from py_backtest.vintage_utils import _resolve_date_column

    date_column = _resolve_date_column(
        "plot_forecast_vs_actual()", date_column, date_col, required=False
    )

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Collect predictions
    preds = backtest_results.collect_predictions(vintage_date=vintage_date)
    preds = preds[preds["wflow_id"] == workflow]

    if len(preds) == 0:
        raise ValueError(f"No predictions found for workflow '{workflow}'")

    # Find actual column
    actual_col = None
    for col in ["actual", ".outcome", "y"]:
        if col in preds.columns:
            actual_col = col
            break

    if actual_col is None or ".pred" not in preds.columns:
        raise ValueError("Cannot plot: missing actual or prediction columns")

    # Find the observation-date column. Precedence: explicit ``date_column``,
    # then ``backtest_results.date_col`` (the VintageCV date column), then the
    # first datetime column that is not a vintage / as-of column. Vintage
    # columns are never auto-picked: many observations share one vintage, so
    # plotting them on the x-axis would silently misplace every point.
    if date_column is None:
        date_column = _resolve_observation_date_col(backtest_results, preds)

    # Sort by date if available
    if date_column and date_column in preds.columns:
        preds = preds.sort_values(date_column)
        x_values = preds[date_column]
        x_title = "Date"
    else:
        x_values = list(range(len(preds)))
        x_title = "Observation Index"

    # Create figure
    fig = go.Figure()

    # Actual values
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=preds[actual_col],
            mode="lines+markers",
            name="Actual",
            line=dict(color=COLORS[0], width=2),
            marker=dict(size=4),
            hovertemplate=f"Actual: %{{y:.4f}}<extra></extra>",
        )
    )

    # Predicted values
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=preds[".pred"],
            mode="lines+markers",
            name="Predicted",
            line=dict(color=COLORS[1], width=2, dash="dash"),
            marker=dict(size=4),
            hovertemplate=f"Predicted: %{{y:.4f}}<extra></extra>",
        )
    )

    # Add prediction intervals if available
    if ".pred_lower" in preds.columns and ".pred_upper" in preds.columns:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([pd.Series(x_values), pd.Series(x_values)[::-1]]),
                y=pd.concat([preds[".pred_upper"], preds[".pred_lower"][::-1]]),
                fill="toself",
                fillcolor=f"rgba(255, 127, 14, 0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Interval",
                hoverinfo="skip",
            )
        )

    # Calculate error metrics for subtitle
    rmse = np.sqrt(((preds[actual_col] - preds[".pred"]) ** 2).mean())
    mae = np.abs(preds[actual_col] - preds[".pred"]).mean()
    corr = np.corrcoef(preds[actual_col], preds[".pred"])[0, 1]

    # Update layout
    vintage_text = f" (Vintage: {vintage_date})" if vintage_date else ""
    fig.update_layout(
        title=dict(
            text=f"Forecast vs Actual - {workflow}{vintage_text}<br>"
            f"<span style='font-size:12px'>RMSE: {rmse:.4f} | MAE: {mae:.4f} | Corr: {corr:.4f}</span>",
            font=dict(size=16),
        ),
        xaxis_title=x_title,
        yaxis_title="Value",
        height=height,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_model_comparison_matrix(
    backtest_results,
    metric: str = "rmse",
    workflows: Optional[List[str]] = None,
    show: bool = False,
    height: int = 600,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot pairwise model comparison matrix.

    Shows scatter plot matrix comparing metrics between all pairs of models,
    helping identify which model performs better in each vintage.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Metric to compare (default "rmse")
        workflows: List of workflow IDs to compare (default: all, max 6)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_model_comparison_matrix(results, metric="rmse")
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Collect per-vintage metrics
    metrics_df = backtest_results.collect_metrics(by_vintage=True, summarize=False)
    metric_data = metrics_df[metrics_df["metric"] == metric]

    if len(metric_data) == 0:
        available = metrics_df["metric"].unique()
        raise ValueError(f"Metric '{metric}' not found. Available: {', '.join(available)}")

    # Filter workflows
    if workflows is None:
        workflows = metric_data["wflow_id"].unique().tolist()

    # Limit to max 6 workflows for readability
    if len(workflows) > 6:
        warnings.warn(f"Limiting comparison to first 6 workflows (out of {len(workflows)})")
        workflows = workflows[:6]

    n_workflows = len(workflows)

    if n_workflows < 2:
        raise ValueError("Need at least 2 workflows to compare")

    # Pivot data for comparison
    pivot_data = metric_data[metric_data["wflow_id"].isin(workflows)].pivot(
        index="vintage_date", columns="wflow_id", values="value"
    )

    # Create subplot grid
    fig = make_subplots(
        rows=n_workflows,
        cols=n_workflows,
        shared_xaxes=False,
        shared_yaxes=False,
        horizontal_spacing=0.03,
        vertical_spacing=0.03,
    )

    # Fill comparison matrix
    for i, wf_i in enumerate(workflows):
        for j, wf_j in enumerate(workflows):
            row = i + 1
            col = j + 1

            if i == j:
                # Diagonal: histogram
                fig.add_trace(
                    go.Histogram(
                        x=pivot_data[wf_i],
                        nbinsx=15,
                        marker_color=COLORS[i % len(COLORS)],
                        opacity=0.7,
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )
            elif i > j:
                # Lower triangle: scatter comparison
                x_vals = pivot_data[wf_j]
                y_vals = pivot_data[wf_i]

                # Determine winner for each point
                colors = [
                    COLORS[2] if x > y else COLORS[3]  # Green if wf_i better, red if wf_j better
                    for x, y in zip(x_vals, y_vals)
                ]

                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=y_vals,
                        mode="markers",
                        marker=dict(size=8, color=colors, opacity=0.7),
                        showlegend=False,
                        hovertemplate=f"{wf_j}: %{{x:.4f}}<br>{wf_i}: %{{y:.4f}}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

                # Add diagonal line
                min_val = min(x_vals.min(), y_vals.min())
                max_val = max(x_vals.max(), y_vals.max())
                fig.add_trace(
                    go.Scatter(
                        x=[min_val, max_val],
                        y=[min_val, max_val],
                        mode="lines",
                        line=dict(color="black", dash="dash", width=1),
                        showlegend=False,
                    ),
                    row=row,
                    col=col,
                )

            else:
                # Upper triangle: win count statistics
                x_vals = pivot_data[wf_j]
                y_vals = pivot_data[wf_i]

                wins_i = (y_vals < x_vals).sum()  # Lower is better
                wins_j = (x_vals < y_vals).sum()
                ties = (x_vals == y_vals).sum()

                # Calculate correlation
                corr = np.corrcoef(x_vals.dropna(), y_vals.dropna())[0, 1]

                fig.add_annotation(
                    x=0.5,
                    y=0.6,
                    xref=f"x{col if row == 1 and col == 1 else (row-1)*n_workflows + col} domain",
                    yref=f"y{row if row == 1 and col == 1 else (row-1)*n_workflows + col} domain",
                    text=f"<b>{wf_i[:15]}</b> wins: {wins_i}<br>"
                    f"<b>{wf_j[:15]}</b> wins: {wins_j}<br>"
                    f"Ties: {ties}<br>"
                    f"Corr: {corr:.2f}",
                    showarrow=False,
                    font=dict(size=9),
                    align="center",
                )

    # Add workflow labels on axes
    for i, wf in enumerate(workflows):
        # Truncate long names
        label = wf[:20] + "..." if len(wf) > 20 else wf

        # Y-axis labels (left)
        fig.update_yaxes(title_text=label if i == 0 else "", row=i + 1, col=1)

        # X-axis labels (bottom)
        fig.update_xaxes(
            title_text=label if i == n_workflows - 1 else "", row=n_workflows, col=i + 1
        )

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Model Comparison Matrix ({metric.upper()})<br>"
            f"<span style='font-size:11px'>Lower triangle: scatter (green = row model better). "
            f"Upper triangle: win counts.</span>",
            font=dict(size=14),
        ),
        height=height,
        width=height,  # Square
        showlegend=False,
    )

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_confidence_intervals(
    backtest_results,
    metric: str = "rmse",
    confidence: float = 0.95,
    workflows: Optional[List[str]] = None,
    show: bool = False,
    height: int = 500,
    theme: str = "emerald_dark",
    **kwargs,
) -> "go.Figure":
    """
    Plot confidence intervals for workflow metrics.

    Shows mean metric with confidence intervals for each workflow,
    useful for understanding statistical uncertainty in comparisons.

    Args:
        backtest_results: BacktestResults object from fit_backtests()
        metric: Metric to plot (default "rmse")
        confidence: Confidence level (default 0.95)
        workflows: List of workflow IDs to plot (default: all)
        show: Whether to display plot immediately
        height: Plot height in pixels
        theme: Theme name for styling (default 'emerald_dark')
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> fig = plot_confidence_intervals(results, "rmse", confidence=0.95)
        >>> fig.show()
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    from py_backtest import BacktestResults

    if not isinstance(backtest_results, BacktestResults):
        raise TypeError("backtest_results must be a BacktestResults object")

    # Compute confidence intervals
    ci_data = backtest_results.compute_confidence_intervals(metric=metric, confidence=confidence)

    if len(ci_data) == 0:
        raise ValueError(f"No data found for metric '{metric}'")

    # Filter workflows
    if workflows is not None:
        ci_data = ci_data[ci_data["wflow_id"].isin(workflows)]

    # Sort by mean
    ci_data = ci_data.sort_values("mean")

    # Create figure
    fig = go.Figure()

    # Error bars
    fig.add_trace(
        go.Scatter(
            x=ci_data["mean"],
            y=ci_data["wflow_id"],
            mode="markers",
            marker=dict(size=10, color=COLORS[0]),
            error_x=dict(
                type="data",
                symmetric=False,
                array=ci_data["ci_upper"] - ci_data["mean"],
                arrayminus=ci_data["mean"] - ci_data["ci_lower"],
                color=COLORS[0],
                thickness=2,
                width=6,
            ),
            name=f"{int(confidence*100)}% CI",
            hovertemplate="<b>%{y}</b><br>"
            f"Mean: %{{x:.4f}}<br>"
            f"CI: [%{{error_x.arrayminus:.4f}}, +%{{error_x.array:.4f}}]<extra></extra>",
        )
    )

    # Add vertical line at best mean
    best_mean = ci_data["mean"].min()
    fig.add_vline(
        x=best_mean,
        line_dash="dash",
        line_color="green",
        opacity=0.5,
        annotation_text="Best",
        annotation_position="top",
    )

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"Workflow Comparison with {int(confidence*100)}% Confidence Intervals ({metric.upper()})",
            font=dict(size=16),
        ),
        xaxis_title=f"{metric.upper()} (lower is better)",
        yaxis_title="Workflow",
        height=max(height, len(ci_data) * 30 + 100),  # Scale height with workflows
        hovermode="closest",
    )

    # Add gridlines
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    # Apply theme
    fig = _apply_plot_theme(fig, theme)

    if show:
        fig.show()

    return fig


def plot_vintage_cv_folds(
    vintage_cv,
    target_col: str = "target",
    max_folds: Optional[int] = None,
    height_per_fold: int = 150,
    train_color: str = "#2ecc71",
    test_color: str = "#e74c3c",
    vintage_line_color: str = "#f39c12",
    theme: str = "emerald_dark",
    show: bool = False,
    **kwargs,
) -> "go.Figure":
    """
    Faceted time series plot of VintageCV folds (interactive Plotly).

    Each subplot shows one fold with training observations in one colour,
    test observations in another, and a vertical dashed line at the vintage
    (as-of) date.

    Args:
        vintage_cv: VintageCV object with folds to visualize
        target_col: Name of the target column to plot on the y-axis
        max_folds: Maximum number of folds to display (default None = all)
        height_per_fold: Pixel height per fold subplot
        train_color: Colour for training observations
        test_color: Colour for test observations
        vintage_line_color: Colour for the vertical vintage-date line
        theme: Theme name for styling ('emerald_dark' or 'emerald_light')
        show: Whether to display plot immediately
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> from py_backtest import VintageCV, plot_vintage_cv_folds
        >>> fig = plot_vintage_cv_folds(vintage_cv, target_col="target")
    """
    if not PLOTLY_AVAILABLE:
        raise ImportError("Plotly required. Install with: pip install plotly")

    folds = list(vintage_cv)
    if max_folds is not None:
        folds = folds[:max_folds]
    n_folds = len(folds)

    # Pre-collect vintage info for subplot titles
    fold_infos = [split.get_vintage_info() for split in folds]
    subplot_titles = [
        f"Fold {i+1} \u2014 as-of {info['vintage_date'].strftime('%Y-%m-%d')}"
        for i, info in enumerate(fold_infos)
    ]

    fig = make_subplots(
        rows=n_folds,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        subplot_titles=subplot_titles,
    )

    for i, (split, info) in enumerate(zip(folds, fold_infos)):
        row = i + 1
        train = split.training()
        test = split.testing()
        date_col = split.split.date_col

        # Training series
        fig.add_trace(
            go.Scatter(
                x=train[date_col],
                y=train[target_col],
                mode="lines+markers",
                name="Train" if i == 0 else None,
                legendgroup="train",
                showlegend=(i == 0),
                line=dict(color=train_color, width=1.5),
                marker=dict(size=4, color=train_color),
                hovertemplate=(
                    f"Fold {row} Train<br>"
                    "Date: %{x}<br>"
                    f"{target_col}: %{{y:.2f}}"
                    "<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

        # Test series
        fig.add_trace(
            go.Scatter(
                x=test[date_col],
                y=test[target_col],
                mode="lines+markers",
                name="Test" if i == 0 else None,
                legendgroup="test",
                showlegend=(i == 0),
                line=dict(color=test_color, width=1.5),
                marker=dict(size=4, color=test_color),
                hovertemplate=(
                    f"Fold {row} Test<br>"
                    "Date: %{x}<br>"
                    f"{target_col}: %{{y:.2f}}"
                    "<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

        # Vertical line at vintage date
        fig.add_vline(
            x=info["vintage_date"],
            line_dash="dash",
            line_color=vintage_line_color,
            line_width=1,
            row=row,
            col=1,
        )

    # Layout
    total_height = max(400, height_per_fold * n_folds + 80)
    bg = "#1a1a2e" if "dark" in theme else "#ffffff"
    fg = "#e0e0e0" if "dark" in theme else "#333333"
    grid = "rgba(255,255,255,0.1)" if "dark" in theme else "rgba(0,0,0,0.1)"

    fig.update_layout(
        height=total_height,
        title=dict(text="VintageCV Fold Structure", font=dict(size=16, color=fg)),
        plot_bgcolor=bg,
        paper_bgcolor=bg,
        font=dict(color=fg),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(size=12),
        ),
        margin=dict(l=60, r=30, t=80, b=40),
    )

    # Style axes
    fig.update_xaxes(showgrid=True, gridcolor=grid, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridcolor=grid, gridwidth=1)
    fig.update_xaxes(title_text="Date", row=n_folds, col=1)

    # Style subplot titles
    for ann in fig.layout.annotations:
        ann.font.size = 10
        ann.font.color = fg

    if show:
        fig.show()

    return fig
