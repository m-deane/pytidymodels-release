"""
Feature-coverage visualizations for engineered time series features.

Renders the non-missing coverage of lagged / rolling / other warm-up-sensitive
features produced by py_recipes steps (step_lag, step_rolling, step_ewm,
step_expanding, ...), so it is obvious at a glance which engineered columns
lose the most rows to warm-up NaNs before they can be fit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from py_visualize.themes import apply_theme

if TYPE_CHECKING:
    from py_recipes.recipe import PreparedRecipe, Recipe


def plot_lag_coverage(
    data: Union[pd.DataFrame, "Recipe", "PreparedRecipe"],
    columns: Optional[List[str]] = None,
    plot_type: str = "bar",
    title: Optional[str] = None,
    height: int = 500,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Visualize non-missing coverage per lagged/rolling engineered feature.

    Lag, rolling-window, expanding-window, and EWM steps all leave the first
    N rows of their output column as NaN (the "warm-up" period).  This makes
    it obvious which engineered columns lose the most rows before they can
    be used for fitting.

    Parameters
    ----------
    data : pd.DataFrame, Recipe, or PreparedRecipe
        Baked feature data.  Accepts:

        - A plain ``pd.DataFrame`` — the already-baked recipe output (or any
          DataFrame with warm-up NaNs) is used directly.
        - A ``py_recipes.Recipe`` built with a template DataFrame (e.g.
          ``recipe(df).step_lag(...)``) — it is prepped and baked against its
          own ``template`` internally.
        - A ``PreparedRecipe`` (the result of ``Recipe.prep(data)``) — it is
          baked against its own ``template`` internally.
    columns : list of str, optional
        Feature columns to compute coverage for.  If ``None``, auto-detects
        every numeric column that has at least one missing value (the
        typical signature of a lag/rolling/warm-up feature).
    plot_type : str, default="bar"
        ``"bar"`` — horizontal bar chart of coverage % per feature.
        ``"heatmap"`` — per-row missingness heatmap (features × row index),
        showing exactly where each feature's warm-up region falls.
    title : str, optional
        Plot title.  Defaults to ``"Feature Coverage (<n> rows)"``.
    height : int, default=500
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.  If ``None``, uses Plotly's default.
    theme : str, default='emerald_dark'
        Theme to apply.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure.

    Raises
    ------
    ValueError
        If no columns are found/given to plot, if requested columns are
        missing from the data, if the data has no rows, or if
        ``plot_type`` is not ``"bar"``/``"heatmap"``.
    TypeError
        If ``data`` is not a DataFrame, Recipe, or PreparedRecipe.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_visualize import plot_lag_coverage
    >>> rec = recipe(df).step_lag(["sales"], lags=[1, 7, 14])
    >>> baked = rec.prep(df).bake(df)
    >>> fig = plot_lag_coverage(baked)
    >>> fig.show()
    """
    baked = _resolve_baked_data(data)

    if len(baked) == 0:
        raise ValueError("data has no rows.")

    if columns is None:
        columns = _auto_detect_warmup_columns(baked)
        if not columns:
            raise ValueError(
                "No columns with missing values were found to plot coverage "
                "for. Pass columns= explicitly to override auto-detection."
            )
    else:
        missing = set(columns) - set(baked.columns)
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

    if plot_type not in ("bar", "heatmap"):
        raise ValueError(f"plot_type must be 'bar' or 'heatmap', got {plot_type!r}")

    n_rows = len(baked)
    coverage_df = _compute_coverage(baked, columns, n_rows)

    if plot_type == "bar":
        fig = _plot_coverage_bar(coverage_df, n_rows)
    else:
        fig = _plot_coverage_heatmap(baked, coverage_df["feature"].tolist())

    layout_config: dict = {
        "title": title or f"Feature Coverage ({n_rows} rows)",
        "height": height,
    }
    if width is not None:
        layout_config["width"] = width
    fig.update_layout(**layout_config)

    return apply_theme(fig, theme)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _resolve_baked_data(data: Any) -> pd.DataFrame:
    """Resolve a DataFrame / Recipe / PreparedRecipe into a baked DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data

    from py_recipes.recipe import PreparedRecipe, Recipe

    if isinstance(data, PreparedRecipe):
        if data.template is None:
            raise ValueError("PreparedRecipe has no template data to bake.")
        return data.bake(data.template)

    if isinstance(data, Recipe):
        if data.template is None:
            raise ValueError(
                "Recipe has no template data. Build it with recipe(data)... "
                "or pass an already-baked DataFrame instead."
            )
        return data.prep(data.template).bake(data.template)

    raise TypeError(
        f"data must be a DataFrame, Recipe, or PreparedRecipe; got {type(data).__name__}"
    )


def _auto_detect_warmup_columns(data: pd.DataFrame) -> List[str]:
    """Numeric columns with at least one missing value (warm-up signature)."""
    numeric_cols = data.select_dtypes(include="number").columns
    return [c for c in numeric_cols if data[c].isna().any()]


def _compute_coverage(data: pd.DataFrame, columns: List[str], n_rows: int) -> pd.DataFrame:
    rows = []
    for col in columns:
        non_missing = int(data[col].notna().sum())
        rows.append(
            {
                "feature": col,
                "non_missing": non_missing,
                "missing": n_rows - non_missing,
                "coverage_pct": round(100.0 * non_missing / n_rows, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("coverage_pct").reset_index(drop=True)


def _coverage_color(pct: float) -> str:
    if pct >= 90:
        return "#10b981"  # emerald: high coverage
    if pct >= 50:
        return "#f59e0b"  # amber: moderate warm-up loss
    return "#ef4444"  # red: heavy warm-up loss


def _plot_coverage_bar(coverage_df: pd.DataFrame, n_rows: int) -> go.Figure:
    colors = [_coverage_color(pct) for pct in coverage_df["coverage_pct"]]
    fig = go.Figure(
        data=go.Bar(
            x=coverage_df["coverage_pct"],
            y=coverage_df["feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{pct:.1f}%" for pct in coverage_df["coverage_pct"]],
            textposition="outside",
            customdata=coverage_df[["non_missing", "missing"]].values,
            hovertemplate=(
                "%{y}<br>Coverage: %{x:.2f}%<br>"
                f"Non-missing: %{{customdata[0]}} / {n_rows}<br>"
                "Missing (warm-up): %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        xaxis_title="Coverage (% non-missing)",
        yaxis_title="",
        xaxis=dict(range=[0, 105]),
    )
    return fig


def _plot_coverage_heatmap(data: pd.DataFrame, features: List[str]) -> go.Figure:
    missing = data[features].isna().astype(int).T.values
    text = np.where(missing == 1, "Missing", "Present")
    fig = go.Figure(
        data=go.Heatmap(
            z=missing,
            y=features,
            x=list(range(len(data))),
            colorscale=[[0, "#10b981"], [1, "#ef4444"]],
            zmin=0,
            zmax=1,
            showscale=False,
            text=text,
            hovertemplate="Feature: %{y}<br>Row: %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Row index", yaxis_title="")
    return fig
