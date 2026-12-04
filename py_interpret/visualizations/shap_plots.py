"""
SHAP visualization functions for model interpretability

Provides 5 core plot types:
1. summary_plot: Global feature importance (beeswarm or bar chart)
2. waterfall_plot: Local explanation for single prediction
3. force_plot: Interactive HTML force plot for single prediction
4. dependence_plot: Partial dependence for single feature
5. temporal_plot: SHAP values over time (for time series)

All functions accept SHAP DataFrames from explain() method and return
matplotlib Figure objects (or HTML for force_plot).
"""

from typing import Optional, Literal, Union
import pandas as pd
import numpy as np
import warnings

# Headless guard: switch to the Agg (non-interactive) backend when no display
# is available (trading servers, CI pipelines, Docker containers).  Must run
# BEFORE the first `import matplotlib.pyplot` so the backend is already set.
# We leave interactive sessions untouched: if a GUI backend is already active
# we never downgrade it.
import matplotlib

try:
    _current_backend = matplotlib.get_backend()
except Exception:
    _current_backend = ""

_HEADLESS_BACKENDS = {"agg", "cairo", "svg", "pdf", "ps", "template"}
_is_already_non_interactive = _current_backend.lower() in _HEADLESS_BACKENDS

if not _is_already_non_interactive:
    import os as _os

    _no_display = not _os.environ.get("DISPLAY") and not _os.environ.get("WAYLAND_DISPLAY")
    _on_mac = _os.uname().sysname == "Darwin" if hasattr(_os, "uname") else False
    if _no_display and not _on_mac:
        matplotlib.use("Agg")

import matplotlib.pyplot as plt
import plotly.graph_objects as go


def summary_plot(
    shap_df: pd.DataFrame,
    plot_type: Literal["beeswarm", "bar"] = "beeswarm",
    max_display: int = 20,
    show: bool = False,
    figsize: tuple = (10, 6),
    **kwargs,
) -> plt.Figure:
    """
    Create SHAP summary plot showing global feature importance.

    For beeswarm plots, each dot represents one observation's SHAP value for a feature.
    Color indicates feature value (red = high, blue = low). For bar plots, shows
    mean absolute SHAP value per feature.

    Args:
        shap_df: SHAP DataFrame from explain() method with columns:
                 observation_id, variable, shap_value, abs_shap, feature_value
        plot_type: "beeswarm" for detailed distribution or "bar" for simple ranking
        max_display: Maximum number of features to display (ranked by importance)
        show: Whether to call plt.show() (default: False — non-blocking, safe on headless
              servers). Pass show=True only when running in an interactive session.
        figsize: Figure size as (width, height)
        **kwargs: Additional arguments passed to SHAP's summary_plot

    Returns:
        matplotlib.figure.Figure object

    Raises:
        ImportError: If shap package not installed
        ValueError: If required columns missing from shap_df

    Examples:
        >>> # Get SHAP values
        >>> shap_df = fit.explain(test_data)
        >>>
        >>> # Beeswarm plot (default)
        >>> fig = summary_plot(shap_df, max_display=15)
        >>>
        >>> # Bar chart for simple ranking
        >>> fig = summary_plot(shap_df, plot_type="bar")
    """
    # Import SHAP
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

    # Validate input
    required_cols = ["observation_id", "variable", "shap_value", "feature_value"]
    _validate_shap_dataframe(shap_df, required_cols)

    # Convert long-format DataFrame to SHAP matrix format
    shap_values, feature_values, feature_names = _convert_to_shap_matrix(shap_df)

    # Create figure
    fig = plt.figure(figsize=figsize)

    # Create summary plot using SHAP's built-in function
    if plot_type == "beeswarm":
        shap.summary_plot(
            shap_values,
            feature_values,
            feature_names=feature_names,
            max_display=max_display,
            show=False,
            plot_type="dot",
            **kwargs,
        )
    elif plot_type == "bar":
        shap.summary_plot(
            shap_values,
            feature_values,
            feature_names=feature_names,
            max_display=max_display,
            show=False,
            plot_type="bar",
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}. Must be 'beeswarm' or 'bar'")

    # Get current figure (SHAP creates its own)
    fig = plt.gcf()
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def waterfall_plot(
    shap_df: pd.DataFrame,
    observation_id: int,
    max_display: int = 10,
    show: bool = False,
    figsize: tuple = (10, 6),
    **kwargs,
) -> plt.Figure:
    """
    Create waterfall plot showing how features contribute to a single prediction.

    Shows the base value (expected prediction), individual feature contributions,
    and final prediction. Features are ordered by absolute SHAP value.

    Args:
        shap_df: SHAP DataFrame from explain() method
        observation_id: Which observation to explain (row index)
        max_display: Maximum number of features to display
        show: Whether to call plt.show() (default: False — non-blocking, safe on headless
              servers). Pass show=True only when running in an interactive session.
        figsize: Figure size as (width, height)
        **kwargs: Additional arguments passed to SHAP's waterfall_plot

    Returns:
        matplotlib.figure.Figure object

    Raises:
        ImportError: If shap package not installed
        ValueError: If observation_id not found in shap_df

    Examples:
        >>> # Explain first observation
        >>> fig = waterfall_plot(shap_df, observation_id=0)
        >>>
        >>> # Explain specific observation with more features
        >>> fig = waterfall_plot(shap_df, observation_id=42, max_display=15)
    """
    # Import SHAP
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

    # Validate input
    required_cols = ["observation_id", "variable", "shap_value", "feature_value", "base_value"]
    _validate_shap_dataframe(shap_df, required_cols)

    # Check observation_id exists
    if observation_id not in shap_df["observation_id"].values:
        raise ValueError(
            f"observation_id {observation_id} not found in shap_df. "
            f"Valid range: 0 to {shap_df['observation_id'].max()}"
        )

    # Filter to single observation
    obs_data = shap_df[shap_df["observation_id"] == observation_id].copy()

    # Sort by absolute SHAP value (descending)
    obs_data = obs_data.sort_values("abs_shap", ascending=False)

    # Get base value and prediction
    base_value = obs_data["base_value"].iloc[0]
    prediction = obs_data["prediction"].iloc[0] if "prediction" in obs_data.columns else None

    # Prepare data for waterfall plot
    feature_names = obs_data["variable"].values
    shap_values = obs_data["shap_value"].values
    feature_values = obs_data["feature_value"].values

    # Create Explanation object for waterfall plot
    # SHAP's waterfall_plot expects an Explanation object
    explanation = shap.Explanation(
        values=shap_values, base_values=base_value, data=feature_values, feature_names=feature_names
    )

    # Create figure
    fig = plt.figure(figsize=figsize)

    # Create waterfall plot
    shap.waterfall_plot(explanation, max_display=max_display, show=False, **kwargs)

    # Get current figure
    fig = plt.gcf()
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def force_plot(
    shap_df: pd.DataFrame,
    observation_id: int,
    matplotlib: bool = False,
    show: bool = False,
    figsize: tuple = (20, 3),
    **kwargs,
) -> Union[str, plt.Figure]:
    """
    Create interactive force plot for a single prediction.

    Force plots show how features push prediction from base value to final value.
    Red features push prediction higher, blue features push it lower.

    Args:
        shap_df: SHAP DataFrame from explain() method
        observation_id: Which observation to explain
        matplotlib: If True, return matplotlib figure instead of HTML (default: False)
        show: Whether to display plot (default: False — non-blocking, safe on headless
              servers). Pass show=True only when running in an interactive session.
        figsize: Figure size (only used if matplotlib=True)
        **kwargs: Additional arguments passed to SHAP's force_plot

    Returns:
        HTML string (if matplotlib=False) or matplotlib.figure.Figure (if matplotlib=True)

    Raises:
        ImportError: If shap package not installed
        ValueError: If observation_id not found

    Examples:
        >>> # Interactive HTML force plot
        >>> html = force_plot(shap_df, observation_id=0)
        >>>
        >>> # Static matplotlib version
        >>> fig = force_plot(shap_df, observation_id=0, matplotlib=True)
    """
    # Import SHAP
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

    # Validate input
    required_cols = ["observation_id", "variable", "shap_value", "feature_value", "base_value"]
    _validate_shap_dataframe(shap_df, required_cols)

    # Check observation_id exists
    if observation_id not in shap_df["observation_id"].values:
        raise ValueError(f"observation_id {observation_id} not found in shap_df")

    # Filter to single observation
    obs_data = shap_df[shap_df["observation_id"] == observation_id].copy()

    # Get data
    base_value = obs_data["base_value"].iloc[0]
    feature_names = obs_data["variable"].values
    shap_values = obs_data["shap_value"].values
    feature_values = obs_data["feature_value"].values

    # Create force plot
    force_plot_obj = shap.force_plot(
        base_value=base_value,
        shap_values=shap_values,
        features=feature_values,
        feature_names=feature_names,
        matplotlib=matplotlib,
        show=False,
        **kwargs,
    )

    if matplotlib:
        # Return matplotlib figure
        fig = plt.gcf()
        fig.set_size_inches(figsize)
        fig.tight_layout()
        if show:
            plt.show()
        return fig
    else:
        # Return HTML
        if show:
            # Display in notebook
            try:
                from IPython.display import display

                display(force_plot_obj)
            except ImportError:
                warnings.warn("IPython not available. Cannot display force plot inline.")
        return force_plot_obj


def dependence_plot(
    shap_df: pd.DataFrame,
    feature: str,
    interaction_feature: Optional[str] = "auto",
    show: bool = False,
    figsize: tuple = (10, 6),
    alpha: float = 0.5,
    **kwargs,
) -> plt.Figure:
    """
    Create SHAP dependence plot for a single feature.

    Shows how SHAP values for a feature vary with the feature's value.
    Color can indicate interaction with another feature.

    Args:
        shap_df: SHAP DataFrame from explain() method
        feature: Which feature to plot
        interaction_feature: Feature to use for color coding:
                             - "auto": Auto-select strongest interaction
                             - Feature name: Use specific feature
                             - None: No color coding
        show: Whether to call plt.show() (default: False — non-blocking, safe on headless
              servers). Pass show=True only when running in an interactive session.
        figsize: Figure size as (width, height)
        alpha: Transparency of scatter points (0-1)
        **kwargs: Additional arguments passed to SHAP's dependence_plot

    Returns:
        matplotlib.figure.Figure object

    Raises:
        ImportError: If shap package not installed
        ValueError: If feature not found in shap_df

    Examples:
        >>> # Dependence plot with auto-detected interaction
        >>> fig = dependence_plot(shap_df, feature="temperature")
        >>>
        >>> # Specify interaction feature
        >>> fig = dependence_plot(shap_df, feature="price", interaction_feature="demand")
        >>>
        >>> # No interaction coloring
        >>> fig = dependence_plot(shap_df, feature="age", interaction_feature=None)
    """
    # Import SHAP
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

    # Validate input
    required_cols = ["observation_id", "variable", "shap_value", "feature_value"]
    _validate_shap_dataframe(shap_df, required_cols)

    # Check feature exists
    if feature not in shap_df["variable"].values:
        available = shap_df["variable"].unique().tolist()
        raise ValueError(f"Feature '{feature}' not found in shap_df. Available: {available}")

    # Convert to SHAP matrix format
    shap_values, feature_values, feature_names = _convert_to_shap_matrix(shap_df)

    # Get feature index
    feature_idx = feature_names.index(feature)

    # Handle interaction feature
    if interaction_feature == "auto":
        interaction_idx = "auto"
    elif interaction_feature is None:
        interaction_idx = None
    else:
        if interaction_feature not in feature_names:
            raise ValueError(
                f"Interaction feature '{interaction_feature}' not found. "
                f"Available: {feature_names}"
            )
        interaction_idx = feature_names.index(interaction_feature)

    # Create figure
    fig = plt.figure(figsize=figsize)

    # Create dependence plot
    shap.dependence_plot(
        ind=feature_idx,
        shap_values=shap_values,
        features=feature_values,
        feature_names=feature_names,
        interaction_index=interaction_idx,
        alpha=alpha,
        show=False,
        **kwargs,
    )

    # Get current figure
    fig = plt.gcf()
    fig.tight_layout()

    if show:
        plt.show()

    return fig


def temporal_plot(
    shap_df: pd.DataFrame,
    features: Optional[Union[str, list]] = None,
    aggregation: Literal["mean", "sum", "abs_mean"] = "mean",
    show: bool = True,
    figsize: tuple = (12, 6),
    plot_type: Literal["line", "area", "bar"] = "line",
    height: int = 500,
    **kwargs,
) -> "go.Figure":
    """
    Create interactive Plotly temporal plot showing how SHAP values evolve over time.

    Visualizes SHAP values across time for time series models. Useful for
    understanding how feature importance changes over time.

    Args:
        shap_df: SHAP DataFrame from explain() with 'date' column
        features: Features to plot:
                  - None: Plot all features (aggregated)
                  - str: Single feature name
                  - list: Multiple feature names
        aggregation: How to aggregate SHAP values:
                     - "mean": Mean SHAP value per timestep
                     - "sum": Sum of SHAP values per timestep
                     - "abs_mean": Mean absolute SHAP value
        show: Whether to call fig.show() (for Plotly)
        figsize: Legacy parameter (use height instead for Plotly)
        plot_type: Type of plot ("line", "area", or "bar")
        height: Plot height in pixels (default 500)
        **kwargs: Additional arguments (currently unused)

    Returns:
        plotly.graph_objects.Figure object

    Raises:
        ValueError: If 'date' column not in shap_df or features not found

    Examples:
        >>> # Plot all features aggregated over time
        >>> fig = temporal_plot(shap_df)
        >>>
        >>> # Plot single feature evolution
        >>> fig = temporal_plot(shap_df, features="temperature")
        >>>
        >>> # Plot multiple features
        >>> fig = temporal_plot(shap_df, features=["price", "demand"], plot_type="area")
        >>>
        >>> # Show absolute importance over time
        >>> fig = temporal_plot(shap_df, aggregation="abs_mean")
    """
    import plotly.graph_objects as go

    # Validate date column exists
    if "date" not in shap_df.columns:
        raise ValueError(
            "SHAP DataFrame must contain 'date' column for temporal plots. "
            "Ensure data passed to explain() had a 'date' column."
        )

    # Validate required columns
    required_cols = ["date", "variable", "shap_value", "observation_id"]
    _validate_shap_dataframe(shap_df, required_cols)

    # Filter features if specified
    if features is not None:
        if isinstance(features, str):
            features = [features]

        # Validate features exist
        available_features = shap_df["variable"].unique()
        missing = set(features) - set(available_features)
        if missing:
            raise ValueError(
                f"Features not found: {missing}. Available: {available_features.tolist()}"
            )

        # Filter data
        plot_data = shap_df[shap_df["variable"].isin(features)].copy()
    else:
        plot_data = shap_df.copy()

    # Aggregate by date and feature
    if aggregation == "mean":
        agg_data = plot_data.groupby(["date", "variable"])["shap_value"].mean().reset_index()
    elif aggregation == "sum":
        agg_data = plot_data.groupby(["date", "variable"])["shap_value"].sum().reset_index()
    elif aggregation == "abs_mean":
        plot_data["abs_shap_value"] = plot_data["shap_value"].abs()
        agg_data = plot_data.groupby(["date", "variable"])["abs_shap_value"].mean().reset_index()
        agg_data = agg_data.rename(columns={"abs_shap_value": "shap_value"})
    else:
        raise ValueError(
            f"Unknown aggregation: {aggregation}. Must be 'mean', 'sum', or 'abs_mean'"
        )

    # Pivot for plotting
    pivot_data = agg_data.pivot(index="date", columns="variable", values="shap_value")

    # Define colors (emerald dark theme palette)
    colors = [
        "#10b981",
        "#f59e0b",
        "#3b82f6",
        "#ef4444",
        "#8b5cf6",
        "#ec4899",
        "#14b8a6",
        "#f97316",
    ]

    # Create Plotly figure
    fig = go.Figure()

    # Add traces for each feature
    for i, feature in enumerate(pivot_data.columns):
        color = colors[i % len(colors)]
        dates = pivot_data.index
        values = pivot_data[feature].values

        if plot_type == "line":
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=values,
                    mode="lines+markers",
                    name=feature,
                    line=dict(color=color, width=2),
                    marker=dict(size=4),
                    hovertemplate=f"{feature}<br>Date: %{{x}}<br>SHAP: %{{y:.4f}}<extra></extra>",
                )
            )
        elif plot_type == "area":
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=values,
                    mode="lines",
                    name=feature,
                    fill="tozeroy",
                    fillcolor=f"rgba{tuple(list(int(color[i:i+2], 16) for i in (1, 3, 5)) + [0.3])}",
                    line=dict(color=color, width=2),
                    hovertemplate=f"{feature}<br>Date: %{{x}}<br>SHAP: %{{y:.4f}}<extra></extra>",
                )
            )
        elif plot_type == "bar":
            fig.add_trace(
                go.Bar(
                    x=dates,
                    y=values,
                    name=feature,
                    marker_color=color,
                    hovertemplate=f"{feature}<br>Date: %{{x}}<br>SHAP: %{{y:.4f}}<extra></extra>",
                )
            )

    # Y-axis label based on aggregation
    ylabel = {
        "mean": "Mean SHAP Value",
        "sum": "Sum of SHAP Values",
        "abs_mean": "Mean |SHAP Value|",
    }[aggregation]

    # Emerald dark theme colors
    bg_primary = "#0f172a"  # slate-900 - main background
    bg_secondary = "#1e293b"  # slate-800 - chart background
    text_primary = "#e2e8f0"  # slate-200
    grid_color = "#334155"  # slate-700
    border_color = "rgba(51, 65, 85, 0.5)"  # slate-700/50

    # Update layout with emerald dark theme
    fig.update_layout(
        title=dict(text="SHAP Values Over Time", font=dict(size=16, color=text_primary)),
        xaxis_title="Date",
        yaxis_title=ylabel,
        height=height,
        hovermode="x unified",
        legend=dict(
            title="Feature",
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(15, 23, 42, 0.95)",
            bordercolor=border_color,
            borderwidth=1,
            font=dict(color=text_primary),
        ),
        plot_bgcolor=bg_secondary,
        paper_bgcolor=bg_primary,
        font_color=text_primary,
        xaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            linecolor=border_color,
            tickfont=dict(color=text_primary),
        ),
        yaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            linecolor=border_color,
            tickfont=dict(color=text_primary),
        ),
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.95)",
            font_size=12,
            font_color=text_primary,
            bordercolor="#10b981",
        ),
    )

    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="#666666", opacity=0.7)

    # Gridlines already configured in layout above
    fig.update_xaxes(showgrid=True, gridwidth=1)
    fig.update_yaxes(showgrid=True, gridwidth=1)

    if show:
        fig.show()

    return fig


# Helper functions
def _validate_shap_dataframe(shap_df: pd.DataFrame, required_cols: list):
    """
    Validate that SHAP DataFrame has required columns.

    Args:
        shap_df: DataFrame to validate
        required_cols: List of required column names

    Raises:
        ValueError: If DataFrame is empty or missing required columns
    """
    if shap_df is None or len(shap_df) == 0:
        raise ValueError("SHAP DataFrame is empty")

    missing_cols = set(required_cols) - set(shap_df.columns)
    if missing_cols:
        raise ValueError(
            f"SHAP DataFrame missing required columns: {missing_cols}. "
            f"Expected columns from explain() method."
        )


def _convert_to_shap_matrix(shap_df: pd.DataFrame) -> tuple:
    """
    Convert long-format SHAP DataFrame to matrix format for SHAP plots.

    Args:
        shap_df: SHAP DataFrame in long format (from explain())

    Returns:
        Tuple of (shap_values, feature_values, feature_names):
        - shap_values: 2D array (n_observations, n_features)
        - feature_values: 2D array (n_observations, n_features)
        - feature_names: List of feature names

    Examples:
        >>> shap_values, feature_values, feature_names = _convert_to_shap_matrix(shap_df)
        >>> print(shap_values.shape)  # (100, 5) for 100 obs, 5 features
    """
    # Get unique observations and features
    observation_ids = sorted(shap_df["observation_id"].unique())
    feature_names = (
        shap_df.groupby("variable")["abs_shap"].mean().sort_values(ascending=False).index.tolist()
    )

    n_obs = len(observation_ids)
    n_features = len(feature_names)

    # Initialize matrices
    shap_values = np.zeros((n_obs, n_features))
    feature_values = np.zeros((n_obs, n_features))

    # Fill matrices
    for i, obs_id in enumerate(observation_ids):
        obs_data = shap_df[shap_df["observation_id"] == obs_id]

        for j, feature in enumerate(feature_names):
            feature_data = obs_data[obs_data["variable"] == feature]

            if len(feature_data) > 0:
                shap_values[i, j] = feature_data["shap_value"].iloc[0]
                feature_values[i, j] = feature_data["feature_value"].iloc[0]

    return shap_values, feature_values, feature_names
