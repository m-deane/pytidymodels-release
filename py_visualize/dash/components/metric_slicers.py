"""Metric range slicer components with mini histograms - Power BI style."""

from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Any

from py_visualize.dash.utils.data_processing import (
    filter_data,
    get_model_unique_values,
)
from py_visualize.dash.utils.contracts import normalize_metric_frame
from py_visualize.dash.utils.metrics import calculate_metric

# Define available metrics for slicers
SLICER_METRICS = [
    # Error Metrics - SMAPE
    {"id": "train_smape", "label": "Train SMAPE", "lower_is_better": True},
    {"id": "test_smape", "label": "Test SMAPE", "lower_is_better": True},
    {"id": "cv_smape", "label": "CV SMAPE", "lower_is_better": True},
    # Error Metrics - RMSE
    {"id": "train_rmse", "label": "Train RMSE", "lower_is_better": True},
    {"id": "test_rmse", "label": "Test RMSE", "lower_is_better": True},
    # Error Metrics - MAE
    {"id": "train_mae", "label": "Train MAE", "lower_is_better": True},
    {"id": "test_mae", "label": "Test MAE", "lower_is_better": True},
    # Error Metrics - MAPE
    {"id": "train_mape", "label": "Train MAPE", "lower_is_better": True},
    {"id": "test_mape", "label": "Test MAPE", "lower_is_better": True},
    # Fit Quality - R-squared
    {"id": "train_r_squared", "label": "Train R²", "lower_is_better": False},
    {"id": "test_r_squared", "label": "Test R²", "lower_is_better": False},
    {"id": "cv_r_squared", "label": "CV R²", "lower_is_better": False},
    # Fit Quality - Adjusted R-squared
    {"id": "adj_rsq", "label": "Adj R²", "lower_is_better": False},
    {"id": "adjusted_r_squared", "label": "Adj R²", "lower_is_better": False},
    # Directional Accuracy
    {"id": "train_mda", "label": "Train MDA", "lower_is_better": False},
    {"id": "test_mda", "label": "Test MDA", "lower_is_better": False},
    # Autocorrelation Diagnostics
    {"id": "durbin_watson", "label": "Durbin-Watson", "lower_is_better": None},  # 2.0 is ideal
    {
        "id": "ljung_box_pvalue",
        "label": "Ljung-Box p",
        "lower_is_better": False,
    },  # Higher = no autocorr
    # Coefficient Statistics
    {"id": "max_p_value", "label": "Max P-Value", "lower_is_better": True},
    {"id": "min_p_value", "label": "Min P-Value", "lower_is_better": True},
    {"id": "mean_p_value", "label": "Mean P-Value", "lower_is_better": True},
    {"id": "max_vif", "label": "Max VIF", "lower_is_better": True},
    {"id": "mean_vif", "label": "Mean VIF", "lower_is_better": True},
    {"id": "num_significant_coefs", "label": "# Sig Coefs", "lower_is_better": False},
    {"id": "num_coefs", "label": "# Coefs", "lower_is_better": None},
    # Heteroscedasticity Diagnostics
    {
        "id": "breusch_pagan_pvalue",
        "label": "Breusch-Pagan p",
        "lower_is_better": False,
    },  # Higher = homoscedastic
    {"id": "white_pvalue", "label": "White Test p", "lower_is_better": False},
    # Normality Diagnostics
    {
        "id": "jarque_bera_pvalue",
        "label": "Jarque-Bera p",
        "lower_is_better": False,
    },  # Higher = normal
    {
        "id": "shapiro_wilk_p",
        "label": "Shapiro-Wilk p",
        "lower_is_better": False,
    },  # Higher = normal
    {"id": "ljung_box_p", "label": "Ljung-Box p", "lower_is_better": False},  # Higher = no autocorr
    # Model Fit Statistics
    {"id": "aic", "label": "AIC", "lower_is_better": True},
    {"id": "bic", "label": "BIC", "lower_is_better": True},
    {"id": "f_statistic", "label": "F-Statistic", "lower_is_better": False},
    {"id": "f_pvalue", "label": "F p-value", "lower_is_better": True},
    {"id": "rse", "label": "RSE", "lower_is_better": True},
    {"id": "residual_std_error", "label": "Residual SE", "lower_is_better": True},
    {"id": "log_likelihood", "label": "Log-Likelihood", "lower_is_better": False},
]

# Default metrics to show in slicers (empty = no filters applied by default)
DEFAULT_SLICER_METRICS = []

# Additional metrics to add when CV results are available
CV_SLICER_METRICS = ["cv_smape", "cv_r_squared"]


def get_available_metrics(model_metrics_df: pd.DataFrame) -> List[str]:
    """
    Extract all numeric metrics available for filtering.

    Excludes identifier columns and non-numeric columns.

    Parameters
    ----------
    model_metrics_df : pd.DataFrame
        Model metrics dataframe

    Returns
    -------
    list
        List of metric column names suitable for filtering
    """
    exclude_cols = {
        "model_id",
        "model",
        "wflow_id",
        "group",
        "formula",
        "model_unique",
        "model_type",
        "preprocessor",
        "split",
    }

    numeric_cols = model_metrics_df.select_dtypes(include=[np.number]).columns.tolist()

    return sorted([col for col in numeric_cols if col not in exclude_cols])


def format_metric_name(metric: str) -> str:
    """
    Format metric name for display (train_smape → Train SMAPE).

    Parameters
    ----------
    metric : str
        Metric column name

    Returns
    -------
    str
        Formatted metric name
    """
    # Longer yardstick names first so ``r_squared`` is one token, not "R Squared".
    text = metric
    for phrase, label in (
        ("adjusted_r_squared", "Adj R²"),
        ("adj_r_squared", "Adj R²"),
        ("r_squared", "R²"),
    ):
        text = text.replace(phrase, label)

    special_cases = {
        "rmse": "RMSE",
        "mae": "MAE",
        "mape": "MAPE",
        "smape": "SMAPE",
        "rsq": "R²",
        "R²": "R²",
        "Adj R²": "Adj R²",
        "aic": "AIC",
        "bic": "BIC",
        "vif": "VIF",
        "mda": "MDA",
    }

    parts = text.split("_")
    formatted = []
    for part in parts:
        if part in special_cases:
            formatted.append(special_cases[part])
        else:
            formatted.append(part.capitalize())

    return " ".join(formatted)


def create_metric_selector_dropdown(theme: str = "emerald_dark") -> html.Div:
    """
    Create the metric selection dropdown component.

    Parameters
    ----------
    theme : str
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Dropdown component for metric selection
    """
    text_color = "#e2e8f0" if theme == "emerald_dark" else "#1e293b"

    return html.Div(
        [
            html.Label(
                "Select Metrics to Filter On:",
                style={
                    "fontWeight": "bold",
                    "fontSize": "11px",
                    "marginBottom": "5px",
                    "color": text_color,
                },
            ),
            dcc.Dropdown(
                id="metric-filter-selector",
                options=[],  # Populated dynamically by callback
                value=DEFAULT_SLICER_METRICS,
                multi=True,
                placeholder="Select metrics to filter on...",
                style={"fontSize": "11px"},
                optionHeight=35,
                maxHeight=300,
            ),
            html.Div(
                id="metric-filter-info",
                style={"fontSize": "9px", "color": "#94a3b8", "marginTop": "3px"},
            ),
        ],
        style={"marginBottom": "15px"},
    )


def create_mini_histogram(
    values: np.ndarray,
    selected_range: Tuple[float, float],
    metric_id: str,
    lower_is_better: Optional[bool] = True,
    n_bins: int = 15,
    height: int = 40,
    width: int = 140,
    display_range: Optional[Tuple[float, float]] = None,
    show_kde: bool = True,
    kde_threshold: int = 8,
) -> go.Figure:
    """
    Create a mini histogram showing distribution of metric values.

    Uses adaptive binning: quantile-based for skewed distributions,
    linear for normal distributions. This prevents extreme values from
    causing bimodal-looking histograms.

    Bars within selected range are highlighted (emerald).
    Bars outside range are dimmed (gray).

    Optionally overlays a KDE (kernel density estimate) curve when the
    histogram has few bins, to better show the distribution shape.

    Parameters
    ----------
    values : np.ndarray
        Array of metric values
    selected_range : tuple
        (min, max) of selected range
    metric_id : str
        Metric identifier
    lower_is_better : bool, optional
        If True, color gradient green->red. If False, red->green. If None, neutral.
    n_bins : int
        Number of histogram bins
    height : int
        Chart height in pixels
    width : int
        Chart width in pixels
    display_range : tuple, optional
        (min, max) for the histogram x-axis. If provided, clips the histogram
        to this range to handle outliers. If None, uses full data range.
    show_kde : bool
        If True, overlay a KDE curve when bins are sparse (default True)
    kde_threshold : int
        Show KDE when histogram has fewer than this many non-empty bins (default 8)

    Returns
    -------
    go.Figure
        Plotly figure with mini histogram and optional KDE overlay
    """
    if len(values) == 0:
        # Return empty figure
        fig = go.Figure()
        fig.update_layout(
            height=height,
            width=width,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Remove NaN values
    clean_values = values[~np.isnan(values)]
    if len(clean_values) == 0:
        fig = go.Figure()
        fig.update_layout(
            height=height,
            width=width,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    # Filter values to display range if provided (for outlier handling)
    if display_range is not None:
        plot_values = np.clip(clean_values, display_range[0], display_range[1])
        hist_range = (display_range[0], display_range[1])
    else:
        hist_range = (float(np.nanmin(clean_values)), float(np.nanmax(clean_values)))
        plot_values = clean_values

    # Check for skewness - use quantile-based binning for highly skewed data
    # Calculate coefficient of variation (CV) and skewness
    if len(plot_values) >= 10:
        std_val = np.std(plot_values)
        mean_val = np.mean(plot_values)
        range_val = np.ptp(plot_values)  # peak-to-peak (max - min)

        # Check if distribution is highly skewed (CV > 1 or large range relative to IQR)
        iqr = np.percentile(plot_values, 75) - np.percentile(plot_values, 25)
        is_skewed = (iqr > 0 and range_val / iqr > 4) or (
            mean_val != 0 and std_val / abs(mean_val) > 1
        )

        if is_skewed and len(plot_values) >= n_bins:
            # Use quantile-based bin edges for better visualization of skewed data
            percentiles = np.linspace(0, 100, n_bins + 1)
            bin_edges = np.percentile(plot_values, percentiles)
            # Ensure unique bin edges (in case of many identical values)
            bin_edges = np.unique(bin_edges)
            if len(bin_edges) < 3:
                # Fall back to linear if all values are the same
                hist, bin_edges = np.histogram(plot_values, bins=n_bins, range=hist_range)
            else:
                hist, bin_edges = np.histogram(plot_values, bins=bin_edges)
        else:
            # Use linear binning for normal distributions
            hist, bin_edges = np.histogram(plot_values, bins=n_bins, range=hist_range)
    else:
        # Not enough data for skewness check, use linear binning
        hist, bin_edges = np.histogram(plot_values, bins=n_bins, range=hist_range)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Determine which bars are in selected range
    in_range = (bin_centers >= selected_range[0]) & (bin_centers <= selected_range[1])

    # Color bars based on selection - using emerald theme colors
    colors = []
    for i, (center, is_in_range) in enumerate(zip(bin_centers, in_range)):
        if not is_in_range:
            colors.append("rgba(100, 116, 139, 0.3)")  # slate-500 dimmed for out of range
        else:
            # Emerald for selected range (matching dashboard theme)
            colors.append("rgba(16, 185, 129, 0.85)")  # emerald-500

    fig = go.Figure(
        data=[
            go.Bar(
                x=bin_centers,
                y=hist,
                marker_color=colors,
                marker_line_width=0,
                hovertemplate="%{x:.2f}: %{y} models<extra></extra>",
            )
        ]
    )

    # Add KDE overlay when histogram has few non-empty bins
    non_empty_bins = np.sum(hist > 0)
    if show_kde and len(plot_values) >= 5 and non_empty_bins < kde_threshold:
        try:
            from scipy import stats

            # Compute KDE
            kde = stats.gaussian_kde(plot_values, bw_method="scott")

            # Generate smooth x values for KDE curve
            x_kde = np.linspace(hist_range[0], hist_range[1], 100)
            y_kde = kde(x_kde)

            # Scale KDE to match histogram height (max of KDE = max of hist)
            max_hist = np.max(hist) if np.max(hist) > 0 else 1
            max_kde = np.max(y_kde) if np.max(y_kde) > 0 else 1
            y_kde_scaled = y_kde * (max_hist / max_kde) * 0.9  # 90% of max for visibility

            # Add KDE curve
            fig.add_trace(
                go.Scatter(
                    x=x_kde,
                    y=y_kde_scaled,
                    mode="lines",
                    line=dict(color="rgba(251, 191, 36, 0.8)", width=2),  # amber-400
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        except Exception:
            # If KDE fails (e.g., singular matrix), just skip it
            pass

    fig.update_layout(
        height=height,
        width=width,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
            range=[hist_range[0], hist_range[1]],  # Fix x-axis to display range
        ),
        yaxis=dict(
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        bargap=0.1,
    )

    return fig


def calculate_robust_range(values: np.ndarray, clip_percentile: float = 2.0) -> Tuple[float, float]:
    """
    Calculate robust min/max range using percentile clipping to handle outliers.

    Uses the specified percentile (default 2%) to clip extreme values.
    This prevents outliers from stretching the histogram range.

    Parameters
    ----------
    values : np.ndarray
        Array of metric values
    clip_percentile : float
        Percentile for clipping (clips both ends). Default 2.0 means
        use 2nd to 98th percentile range.

    Returns
    -------
    tuple
        (robust_min, robust_max) with outliers excluded
    """
    if len(values) == 0:
        return (0.0, 1.0)

    # Remove NaN values
    clean_values = values[~np.isnan(values)]
    if len(clean_values) == 0:
        return (0.0, 1.0)

    # Calculate percentile-based bounds
    lower_percentile = clip_percentile
    upper_percentile = 100 - clip_percentile

    robust_min = float(np.percentile(clean_values, lower_percentile))
    robust_max = float(np.percentile(clean_values, upper_percentile))

    # If all values are the same, expand slightly
    if robust_min == robust_max:
        epsilon = abs(robust_min) * 0.1 if robust_min != 0 else 0.1
        robust_min -= epsilon
        robust_max += epsilon

    return (robust_min, robust_max)


def create_metric_slicer(
    metric_id: str,
    label: str,
    min_val: float,
    max_val: float,
    current_range: Optional[Tuple[float, float]] = None,
    values: Optional[np.ndarray] = None,
    prefix: str = "compare-",
    use_pattern_matching: bool = False,
    theme: str = "emerald_dark",
    use_robust_range: bool = True,
) -> dbc.Card:
    """
    Create a single metric slicer component with mini histogram.

    Layout:
    ┌─────────────────────────┐
    │ Label                   │
    │ ▃▄█▇▅▃▂▁▂▃▅▇█▄▃        │  <- Mini histogram
    │ [min] ○────────○ [max]  │  <- Input boxes + range slider
    └─────────────────────────┘

    Parameters
    ----------
    metric_id : str
        Unique metric identifier
    label : str
        Display label
    min_val : float
        Minimum value in data
    max_val : float
        Maximum value in data
    current_range : tuple, optional
        Current selected (min, max). Defaults to full range.
    values : np.ndarray, optional
        Array of values for histogram
    prefix : str
        ID prefix for components
    use_pattern_matching : bool
        If True, uses pattern-matching IDs for dynamic metrics
    theme : str
        Theme name ('emerald_dark' or 'light')
    use_robust_range : bool
        If True, uses percentile-based range to handle outliers

    Returns
    -------
    dbc.Card
        Card component containing the slicer
    """
    # Calculate robust range if values provided and outlier handling enabled
    display_min = min_val
    display_max = max_val
    data_min = min_val
    data_max = max_val

    if values is not None and len(values) > 0 and use_robust_range:
        # Store actual data bounds
        data_min = float(np.nanmin(values))
        data_max = float(np.nanmax(values))

        # Calculate display bounds using robust range (excludes outliers)
        display_min, display_max = calculate_robust_range(values, clip_percentile=2.0)

        # Ensure display range covers at least 80% of the data
        if display_min > data_min or display_max < data_max:
            # Count how many values fall within robust range - protect against division by zero
            n_values = len(values)
            if n_values == 0:
                coverage = 1.0  # No data, consider fully covered
            else:
                in_range_count = np.sum((values >= display_min) & (values <= display_max))
                coverage = in_range_count / n_values

            # If coverage is too low, expand to include more data
            if coverage < 0.90:
                display_min, display_max = calculate_robust_range(values, clip_percentile=1.0)

    if current_range is None:
        current_range = (display_min, display_max)

    # Create histogram figure if values provided
    if values is not None and len(values) > 0:
        hist_fig = create_mini_histogram(
            values,
            current_range,
            metric_id,
            height=50,
            width=170,
            display_range=(display_min, display_max),  # Pass display range for histogram
        )
        histogram_component = dcc.Graph(
            id=f"{prefix}slicer-hist-{metric_id}",
            figure=hist_fig,
            config={"displayModeBar": False, "staticPlot": False},
            style={"height": "50px"},
        )
    else:
        histogram_component = html.Div(style={"height": "50px"})

    # Calculate step size based on display range (not data range)
    range_span = display_max - display_min
    if range_span > 0:
        step = range_span / 100  # 100 steps across range
        # Round step to sensible precision
        if step < 0.001:
            step = 0.0001
        elif step < 0.01:
            step = 0.001
        elif step < 0.1:
            step = 0.01
        elif step < 1:
            step = 0.1
        else:
            step = round(step, 1)
    else:
        step = 0.01

    # Format display precision based on range
    if range_span < 0.1:
        precision = 4
    elif range_span < 1:
        precision = 3
    elif range_span < 10:
        precision = 2
    else:
        precision = 1

    return dbc.Card(
        [
            dbc.CardBody(
                [
                    # Label
                    html.Div(
                        label,
                        style={
                            "fontSize": "12px",
                            "fontWeight": "bold",
                            "color": "#e2e8f0" if theme == "emerald_dark" else "#1e293b",
                            "marginBottom": "6px",
                            "textAlign": "center",
                            "whiteSpace": "nowrap",
                            "overflow": "hidden",
                            "textOverflow": "ellipsis",
                        },
                    ),
                    # Mini histogram
                    html.Div(histogram_component, style={"marginBottom": "10px"}),
                    # Min/Max input row - IMPROVED: removed min/max constraints, increased debounce
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    dbc.Input(
                                        id=(
                                            {"type": f"{prefix}metric-min", "metric": metric_id}
                                            if use_pattern_matching
                                            else f"{prefix}slicer-min-{metric_id}"
                                        ),
                                        type="number",
                                        value=round(current_range[0], precision),
                                        # REMOVED: min/max constraints to allow free typing
                                        step="any",  # Allow any decimal input
                                        size="sm",
                                        debounce=True,  # Wait for user to finish typing
                                        persistence=True,  # Persist value
                                        persistence_type="session",
                                        className="metric-slicer-input",
                                        style={
                                            "fontSize": "11px",
                                            "padding": "6px 8px",
                                            "width": "100%",
                                            "minHeight": "34px",
                                            "textAlign": "center",
                                        },
                                    ),
                                ],
                                width=5,
                                style={"paddingRight": "3px"},
                            ),
                            dbc.Col(
                                [
                                    html.Div(
                                        "–",
                                        style={
                                            "textAlign": "center",
                                            "fontSize": "12px",
                                            "lineHeight": "34px",
                                            "color": "#94a3b8",
                                        },
                                        **{"aria-hidden": "true"},
                                    ),
                                ],
                                width=2,
                            ),
                            dbc.Col(
                                [
                                    dbc.Input(
                                        id=(
                                            {"type": f"{prefix}metric-max", "metric": metric_id}
                                            if use_pattern_matching
                                            else f"{prefix}slicer-max-{metric_id}"
                                        ),
                                        type="number",
                                        value=round(current_range[1], precision),
                                        # REMOVED: min/max constraints to allow free typing
                                        step="any",  # Allow any decimal input
                                        size="sm",
                                        debounce=True,
                                        persistence=True,
                                        persistence_type="session",
                                        className="metric-slicer-input",
                                        style={
                                            "fontSize": "11px",
                                            "padding": "6px 8px",
                                            "width": "100%",
                                            "minHeight": "34px",
                                            "textAlign": "center",
                                        },
                                    ),
                                ],
                                width=5,
                                style={"paddingLeft": "3px"},
                            ),
                        ],
                        className="g-0",
                        style={"marginBottom": "8px"},
                    ),
                    # Validation message (hidden by default, shown when min > max)
                    html.Div(
                        id=(
                            {"type": f"{prefix}metric-validation", "metric": metric_id}
                            if use_pattern_matching
                            else f"{prefix}slicer-validation-{metric_id}"
                        ),
                        children="",
                        style={"display": "none"},
                        className="metric-slicer-validation-msg",
                    ),
                    # Range slider - uses display range (outlier-resistant)
                    html.Div(
                        [
                            dcc.RangeSlider(
                                id=(
                                    {"type": f"{prefix}metric-slider", "metric": metric_id}
                                    if use_pattern_matching
                                    else f"{prefix}slicer-slider-{metric_id}"
                                ),
                                min=display_min,
                                max=display_max,
                                value=[current_range[0], current_range[1]],
                                step=step,
                                marks=None,
                                tooltip={"placement": "bottom", "always_visible": False},
                                className="metric-range-slider",
                            ),
                        ],
                        **{"aria-label": f"{label} range slider"},
                    ),
                ],
                style={"padding": "12px 10px"},
            ),
        ],
        style={
            "width": "200px",
            "marginRight": "12px",
            "marginBottom": "12px",
            "backgroundColor": "#1e293b" if theme == "emerald_dark" else "#ffffff",
            "border": f'1px solid {"#475569" if theme == "emerald_dark" else "#e2e8f0"}',
            "borderRadius": "4px",
        },
    )


def calculate_model_metrics(
    outputs: pd.DataFrame,
    stats: pd.DataFrame,
    coefficients: pd.DataFrame,
    cv_results: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Calculate metrics per model for slicer filtering.

    Returns DataFrame with columns:
    - model_id: Unique model identifier
    - train_smape, test_smape, cv_smape: SMAPE by split
    - train_r_squared, test_r_squared, cv_r_squared: R-squared by split
    - train_mda, test_mda: MDA by split
    - durbin_watson: Durbin-Watson statistic
    - max_p_value: Maximum p-value from coefficients

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    stats : pd.DataFrame
        Model statistics
    coefficients : pd.DataFrame
        Model coefficients
    cv_results : pd.DataFrame, optional
        Cross-validation results

    Returns
    -------
    pd.DataFrame
        Model metrics DataFrame with one row per model
    """
    if outputs.empty:
        return pd.DataFrame()

    # ── Helper: build model_unique column consistently ────────────────────────
    def _add_model_unique(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "wflow_id" in df.columns and "group" in df.columns and "model" in df.columns:
            df["model_unique"] = (
                df["wflow_id"].astype(str)
                + " | "
                + df["group"].astype(str)
                + " | "
                + df["model"].astype(str)
            )
        elif "wflow_id" in df.columns and "model" in df.columns:
            df["model_unique"] = df["wflow_id"].astype(str) + " | " + df["model"].astype(str)
        elif "model" in df.columns:
            df["model_unique"] = df["model"].astype(str)
        else:
            df["model_unique"] = ""
        return df

    outputs_df = _add_model_unique(outputs)

    # ── 1. Compute output-based metrics via groupby (replaces per-model loop) ─
    def _split_metrics(grp: pd.DataFrame) -> pd.Series:
        if "actuals" not in grp.columns or "fitted" not in grp.columns:
            return pd.Series(dtype=float)
        a = grp["actuals"].dropna().values
        f = grp["fitted"].dropna().values
        n = min(len(a), len(f))
        if n == 0:
            return pd.Series(dtype=float)
        a, f = a[:n], f[:n]
        return pd.Series(
            {
                "smape": calculate_metric(a, f, "smape"),
                "r_squared": calculate_metric(a, f, "r_squared"),
                "mda": calculate_metric(a, f, "mda"),
                "rmse": calculate_metric(a, f, "rmse"),
                "mae": calculate_metric(a, f, "mae"),
                "mape": calculate_metric(a, f, "mape"),
            }
        )

    group_cols = ["model_unique", "split"] if "split" in outputs_df.columns else ["model_unique"]
    split_metrics = (
        outputs_df.groupby(group_cols, group_keys=False)
        .apply(_split_metrics, include_groups=False)
        .reset_index()
    )

    metric_names = ["smape", "r_squared", "mda", "rmse", "mae", "mape"]
    existing_metrics = [m for m in metric_names if m in split_metrics.columns]

    if "split" in split_metrics.columns and existing_metrics:
        split_pivot = split_metrics.pivot_table(
            index="model_unique", columns="split", values=existing_metrics, aggfunc="first"
        )
        # Flatten MultiIndex: ('smape', 'train') → 'train_smape'
        split_pivot.columns = [f"{split}_{metric}" for metric, split in split_pivot.columns]
        split_pivot = split_pivot.reset_index()
    else:
        split_pivot = split_metrics

    # ── 2. Stats pivot (durbin_watson, AIC, BIC, etc.) ───────────────────────
    STAT_METRICS = [
        "durbin_watson",
        "aic",
        "bic",
        "adj_rsq",
        "adjusted_r_squared",
        "f_statistic",
        "f_pvalue",
        "breusch_pagan_pvalue",
        "jarque_bera_pvalue",
        "ljung_box_pvalue",
        "ljung_box_p",
        "shapiro_wilk_p",
        "white_pvalue",
        "rse",
        "residual_std_error",
        "log_likelihood",
    ]
    if not stats.empty and "metric" in stats.columns and "value" in stats.columns:
        stats_df = _add_model_unique(stats)
        stats_df["value"] = pd.to_numeric(stats_df["value"], errors="coerce")
        stats_filtered = stats_df[stats_df["metric"].isin(STAT_METRICS)]
        if not stats_filtered.empty:
            stats_wide = stats_filtered.pivot_table(
                index="model_unique", columns="metric", values="value", aggfunc="first"
            ).reset_index()
            stats_wide.columns.name = None
        else:
            stats_wide = pd.DataFrame(columns=["model_unique"])
    else:
        stats_wide = pd.DataFrame(columns=["model_unique"])

    # ── 3. Coefficient aggregations ───────────────────────────────────────────
    coef_parts: list = []
    if not coefficients.empty:
        coefs_df = _add_model_unique(coefficients)
        coef_parts.append(coefs_df.groupby("model_unique").size().reset_index(name="num_coefs"))
        if "p_value" in coefs_df.columns:
            pval_df = (
                coefs_df.dropna(subset=["p_value"])
                .groupby("model_unique")["p_value"]
                .agg(max_p_value="max", min_p_value="min", mean_p_value="mean")
                .reset_index()
            )
            sig_df = (
                coefs_df.dropna(subset=["p_value"])
                .assign(_sig=lambda d: d["p_value"] < 0.05)
                .groupby("model_unique")["_sig"]
                .sum()
                .reset_index(name="num_significant_coefs")
            )
            coef_parts.extend([pval_df, sig_df])
        if "vif" in coefs_df.columns:
            vif_df = (
                coefs_df.dropna(subset=["vif"])
                .groupby("model_unique")["vif"]
                .agg(max_vif="max", mean_vif="mean")
                .reset_index()
            )
            coef_parts.append(vif_df)

    if coef_parts:
        coef_wide = coef_parts[0]
        for part in coef_parts[1:]:
            coef_wide = coef_wide.merge(part, on="model_unique", how="outer")
    else:
        coef_wide = pd.DataFrame(columns=["model_unique"])

    # ── 4. CV metrics ─────────────────────────────────────────────────────────
    if cv_results is not None and not cv_results.empty and "metric" in cv_results.columns:
        cv_df = _add_model_unique(cv_results)
        cv_metric_col = next((c for c in ("mean", "value") if c in cv_df.columns), None)
        if cv_metric_col:
            cv_df = normalize_metric_frame(cv_df)
            cv_wanted = ["smape", "r_squared", "rmse", "mae", "mape", "mda"]
            cv_filtered = cv_df[cv_df["metric"].isin(cv_wanted)]
            if not cv_filtered.empty:
                cv_wide = cv_filtered.pivot_table(
                    index="model_unique", columns="metric", values=cv_metric_col, aggfunc="mean"
                ).reset_index()
                cv_wide.columns = ["model_unique"] + [f"cv_{m}" for m in cv_wide.columns[1:]]
                cv_wide.columns.name = None
            else:
                cv_wide = pd.DataFrame(columns=["model_unique"])
        else:
            cv_wide = pd.DataFrame(columns=["model_unique"])
    else:
        cv_wide = pd.DataFrame(columns=["model_unique"])

    # ── 5. Join everything on model_unique ────────────────────────────────────
    result = split_pivot
    for part in [stats_wide, coef_wide, cv_wide]:
        if not part.empty and len(part.columns) > 1:
            result = result.merge(part, on="model_unique", how="left")

    # Restrict to model IDs that actually appear in outputs
    valid_ids = set(get_model_unique_values(outputs))
    if valid_ids:
        result = result[result["model_unique"].isin(valid_ids)]

    result = result.rename(columns={"model_unique": "model_id"})
    return result.reset_index(drop=True)


def create_metric_slicers_row(
    model_metrics_df: pd.DataFrame,
    prefix: str = "compare-",
    metrics: Optional[List[str]] = None,
    use_pattern_matching: bool = False,
    theme: str = "emerald_dark",
    use_robust_range: bool = True,
    preserved_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[html.Div, Dict[str, Any]]:
    """
    Create a row of metric slicers for model filtering.

    Parameters
    ----------
    model_metrics_df : pd.DataFrame
        DataFrame with one row per model and metric columns
    prefix : str
        ID prefix for components
    metrics : list, optional
        List of metric IDs to show. If None, shows default metrics.
    use_pattern_matching : bool, optional
        If True, uses pattern-matching IDs for dynamic metric selection
    theme : str
        Theme name ('emerald_dark' or 'light')
    use_robust_range : bool
        If True, uses percentile-based range to handle outliers in histograms
    preserved_ranges : dict, optional
        Dict of {metric_id: (min, max)} to preserve existing slider values.
        If a metric has a preserved range, use it instead of defaulting to full range.

    Returns
    -------
    tuple
        (html.Div containing all slicer components, dict of slicer bounds data)
    """
    if metrics is None:
        metrics = DEFAULT_SLICER_METRICS

    if preserved_ranges is None:
        preserved_ranges = {}

    slicers = []
    slicer_data = {}  # Store min/max for each metric

    for metric_id in metrics:
        if metric_id not in model_metrics_df.columns:
            continue

        values = model_metrics_df[metric_id].dropna().values
        if len(values) == 0:
            continue

        # Calculate both actual data bounds and display bounds
        data_min = float(values.min())
        data_max = float(values.max())

        # Calculate robust display range (handles outliers)
        if use_robust_range and len(values) >= 5:  # Need enough data for percentiles
            display_min, display_max = calculate_robust_range(values, clip_percentile=2.0)
        else:
            display_min, display_max = data_min, data_max

        # Handle edge case where min == max (add small epsilon)
        if display_min == display_max:
            epsilon = abs(display_min) * 0.01 if display_min != 0 else 0.01
            display_min = display_min - epsilon
            display_max = display_max + epsilon

        # Use preserved range if available, otherwise use display range
        if metric_id in preserved_ranges:
            current_min, current_max = preserved_ranges[metric_id]
            # Ensure preserved values are within valid bounds
            current_min = max(display_min, min(display_max, current_min))
            current_max = max(display_min, min(display_max, current_max))
        else:
            current_min, current_max = display_min, display_max

        # Store bounds for filtering - include both data and display bounds
        slicer_data[metric_id] = {
            "min": display_min,  # Display min (for reset)
            "max": display_max,  # Display max (for reset)
            "data_min": data_min,  # Actual data min
            "data_max": data_max,  # Actual data max
            "current_min": current_min,
            "current_max": current_max,
        }

        # Format metric label
        metric_label = format_metric_name(metric_id)

        slicer = create_metric_slicer(
            metric_id=metric_id,
            label=metric_label,
            min_val=data_min,  # Pass actual data bounds
            max_val=data_max,
            current_range=(current_min, current_max),  # Use preserved or default range
            values=values,
            prefix=prefix,
            use_pattern_matching=use_pattern_matching,
            theme=theme,
            use_robust_range=use_robust_range,
        )
        slicers.append(slicer)

    if not slicers:
        return (
            html.Div(
                "No metrics available for filtering", style={"color": "#94a3b8", "fontSize": "11px"}
            ),
            {},
        )

    return (
        html.Div(
            [
                # Header row with title and reset button
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Span(
                                    "Filter by Metrics",
                                    style={
                                        "fontWeight": "bold",
                                        "fontSize": "12px",
                                        "color": "#10b981",  # emerald-500 for dark theme
                                    },
                                ),
                            ],
                            width="auto",
                        ),
                        dbc.Col(
                            [
                                dbc.Button(
                                    "Reset All",
                                    id=f"{prefix}slicer-reset-btn",
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                    style={"fontSize": "10px", "padding": "2px 8px"},
                                ),
                            ],
                            width="auto",
                        ),
                    ],
                    justify="between",
                    align="center",
                    className="mb-2",
                ),
                # Slicers in a flex row
                html.Div(
                    slicers,
                    style={
                        "display": "flex",
                        "flexWrap": "nowrap",  # Display on one line with scroll
                        "alignItems": "flex-start",
                    },
                ),
            ],
            className="metric-slicers-container",
            style={
                "backgroundColor": "rgba(30, 41, 59, 0.4)",
                "border": "1px solid rgba(51, 65, 85, 0.5)",
                "borderRadius": "6px",
                "padding": "10px",
                "marginBottom": "16px",
                "overflowX": "auto",  # Enable horizontal scrolling
            },
        ),
        slicer_data,
    )


def filter_models_by_slicers(
    model_metrics_df: pd.DataFrame,
    slicer_filters: Dict[str, Dict[str, float]],
) -> List[str]:
    """
    Filter model IDs based on slicer range selections.

    Parameters
    ----------
    model_metrics_df : pd.DataFrame
        DataFrame with model_id and metric columns
    slicer_filters : dict
        Dict of {metric_id: {'min': float, 'max': float}}

    Returns
    -------
    list
        List of model_ids that pass all filters
    """
    if model_metrics_df.empty:
        return []

    mask = pd.Series([True] * len(model_metrics_df), index=model_metrics_df.index)

    for metric_id, bounds in slicer_filters.items():
        if metric_id not in model_metrics_df.columns:
            continue

        min_val = bounds.get("min")
        max_val = bounds.get("max")

        if min_val is not None:
            mask &= (model_metrics_df[metric_id] >= min_val) | model_metrics_df[metric_id].isna()
        if max_val is not None:
            mask &= (model_metrics_df[metric_id] <= max_val) | model_metrics_df[metric_id].isna()

    filtered = model_metrics_df[mask]

    if "model_id" in filtered.columns:
        return filtered["model_id"].tolist()
    return []
