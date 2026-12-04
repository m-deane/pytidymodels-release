"""
ALE (Accumulated Local Effects) curves for model interpretation.

This module is now a thin compatibility shim. The canonical implementation
lives in :mod:`py_sensitivity.engines.ale`; this module exposes the legacy
single-feature ``compute_ale()``, ``compute_ale_all_features()``, and
``plot_ale_curve()`` API so existing py_story callers keep working.

Usage:
    from py_story.analysis import compute_ale

    ale_df = compute_ale(fit, data, feature='temperature')
"""

from typing import Optional
import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go

from py_parsnip.model_spec import ModelFit


def compute_ale(
    fit: "ModelFit",
    data: pd.DataFrame,
    feature: str,
    n_bins: int = 20,
    min_samples_per_bin: Optional[int] = None,
    target_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compute ALE curve for a feature.

    ALE curves show the average effect of a feature on predictions,
    accounting for correlations with other features. Unlike PDPs,
    ALE curves are unbiased even when features are correlated.

    .. note::
       This function delegates to
       ``py_sensitivity.sensitivity(method='ale', variables=[feature])``.
       The behavior matches the original py_story implementation but the
       computation now lives in :mod:`py_sensitivity.engines.ale`.

    Parameters
    ----------
    fit : ModelFit
        Fitted model
    data : pd.DataFrame
        Data to compute ALE on
    feature : str
        Feature to analyze
    n_bins : int
        Number of bins to divide feature range into
    min_samples_per_bin : int, optional
        Minimum samples required per bin. If None, automatically set to
        max(1, n_samples / (n_bins * 2)) for adaptive handling of small datasets.
    target_col : str, optional
        Outcome column name. Auto-inferred from the workflow's formula if
        omitted.

    Returns
    -------
    pd.DataFrame
        ALE curve with columns:
        - feature_value: Bin center
        - ale: Accumulated local effect
        - n_samples: Number of samples in bin

    Examples
    --------
    >>> ale_df = compute_ale(fit, data, feature='temperature', n_bins=50)
    >>> # Plot ALE curve
    >>> import plotly.express as px
    >>> fig = px.line(ale_df, x='feature_value', y='ale',
    ...               title='ALE Curve for Temperature')
    >>> fig.show()
    """
    if feature not in data.columns:
        raise ValueError(f"Feature '{feature}' not in data")

    from py_sensitivity import sensitivity as _sensitivity

    try:
        result = _sensitivity(
            fit=fit,
            data=data,
            method="ale",
            variables=[feature],
            target=target_col,
            n_bins=n_bins,
            min_samples_per_bin=min_samples_per_bin,
            exclude_deterministic=False,
            caveats=False,
        )
    except Exception as exc:
        warnings.warn(
            f"py_sensitivity ALE failed for {feature!r}: {exc}. " f"Returning empty result."
        )
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    if result.curves is None or result.curves.empty:
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    sub = result.curves[result.curves["feature"] == feature]
    if sub.empty:
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    return pd.DataFrame(
        {
            "feature_value": sub["feature_value"].values,
            "ale": sub["effect"].values,
            "n_samples": sub["n_samples"].values,
        }
    )


def compute_ale_all_features(
    fit: "ModelFit", data: pd.DataFrame, features: Optional[list] = None, n_bins: int = 20
) -> dict:
    """
    Compute ALE curves for all features.

    Parameters
    ----------
    fit : ModelFit
        Fitted model
    data : pd.DataFrame
        Data to compute ALE on
    features : list, optional
        Specific features to compute ALE for (default: all numeric)
    n_bins : int
        Number of bins per feature

    Returns
    -------
    dict
        Maps feature name → ALE DataFrame

    Examples
    --------
    >>> ale_curves = compute_ale_all_features(fit, data)
    >>> for feature, ale_df in ale_curves.items():
    ...     print(f"{feature}: {len(ale_df)} bins")
    """
    if features is None:
        features = data.select_dtypes(include=[np.number]).columns.tolist()

    ale_curves = {}

    for feature in features:
        try:
            ale_df = compute_ale(fit, data, feature, n_bins=n_bins)
            ale_curves[feature] = ale_df
        except Exception as e:
            warnings.warn(f"ALE computation failed for {feature}: {str(e)}")

    return ale_curves


def plot_ale_curve(
    ale_df: pd.DataFrame,
    feature_name: str,
    title: Optional[str] = None,
    height: int = 400,
    theme: str = "emerald_dark",
) -> "go.Figure":
    """
    Plot ALE curve.

    Parameters
    ----------
    ale_df : pd.DataFrame
        ALE DataFrame from compute_ale()
    feature_name : str
        Feature name for labels
    title : str, optional
        Plot title
    height : int
        Plot height
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive ALE curve plot

    Examples
    --------
    >>> fig = plot_ale_curve(ale_df, 'temperature')
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required. Install with: pip install plotly>=5.0.0")

    if title is None:
        title = f"ALE Curve: {feature_name}"

    # Create figure
    fig = go.Figure()

    # Handle empty DataFrame
    if len(ale_df) == 0:
        fig.add_annotation(
            text="No data available.<br>Try reducing n_bins or min_samples_per_bin.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            xanchor="center",
            yanchor="middle",
            font=dict(size=14, color="#7f8c8d"),
            showarrow=False,
        )
        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
            height=height,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            plot_bgcolor="white",
            paper_bgcolor="#F8F9FA",
        )
        return fig

    # ALE curve
    fig.add_trace(
        go.Scatter(
            x=ale_df["feature_value"],
            y=ale_df["ale"],
            mode="lines",
            name="ALE",
            line=dict(color="#3498db", width=3),
            hovertemplate=f"<b>{feature_name}</b>: %{{x:.2f}}<br>ALE: %{{y:.2f}}<extra></extra>",
        )
    )

    # Zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis_title=feature_name,
        yaxis_title="Accumulated Local Effect",
        height=height,
        plot_bgcolor="white",
        paper_bgcolor="#F8F9FA",
        hovermode="closest",
        showlegend=False,
    )

    # Update axes
    fig.update_xaxes(showgrid=True, gridcolor="rgba(0,0,0,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(0,0,0,0.1)")

    # Apply theme
    from py_story.visualizations.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig
