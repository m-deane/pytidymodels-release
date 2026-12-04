"""
Correlation visualization plots with Plotly

Interactive correlation heatmaps and top-pairs bar charts for exploratory data analysis.
"""

from typing import Optional, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def plot_correlation(
    data: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "pearson",
    threshold: Optional[float] = None,
    mask_upper: bool = False,
    annotate: bool = True,
    cluster: bool = False,
    title: Optional[str] = None,
    height: int = 600,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Create an interactive correlation matrix heatmap.

    Parameters
    ----------
    data : pd.DataFrame
        Input data. Non-numeric columns are automatically excluded.
    columns : list of str, optional
        Columns to include. If None, all numeric columns are used.
    method : str, default='pearson'
        Correlation method: 'pearson', 'spearman', or 'kendall'.
    threshold : float, optional
        If set, cells with absolute correlation >= threshold are shown in
        bold annotation text.
    mask_upper : bool, default=False
        If True, hide the upper triangle of the matrix (show lower only).
    annotate : bool, default=True
        If True, display correlation values as text in each cell.
    cluster : bool, default=False
        If True, reorder columns/rows using hierarchical clustering
        (requires scipy).
    title : str, optional
        Plot title. If None, auto-generates based on method.
    height : int, default=600
        Plot height in pixels.
    width : int, optional
        Plot width in pixels. If None, defaults to height (square).
    theme : str, default='emerald_dark'
        Theme to apply.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly heatmap figure.

    Examples
    --------
    >>> import pandas as pd
    >>> from py_visualize import plot_correlation
    >>> df = pd.DataFrame({'a': [1,2,3], 'b': [3,2,1], 'c': [1,3,2]})
    >>> fig = plot_correlation(df)
    >>> fig.show()
    """
    numeric_df = _select_numeric(data, columns)

    if numeric_df.shape[1] == 0:
        raise ValueError("No numeric columns found in data.")

    corr = numeric_df.corr(method=method)

    if cluster:
        order = _cluster_order(corr)
        corr = corr.iloc[order, order]

    labels = list(corr.columns)
    z = corr.values.copy()

    if mask_upper:
        mask = np.triu(np.ones_like(z, dtype=bool), k=1)
        z[mask] = np.nan

    # Build annotation text
    text = None
    if annotate:
        text = _build_annotations(z, threshold)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=text,
            texttemplate="%{text}" if annotate else None,
            hovertemplate=("%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>"),
            colorbar=dict(title="Correlation", tickvals=[-1, -0.5, 0, 0.5, 1]),
        )
    )

    layout_config = {
        "title": title or f"Correlation Matrix ({method.title()})",
        "height": height,
        "width": width or height,
        "xaxis": dict(side="bottom", tickangle=-45),
        "yaxis": dict(autorange="reversed"),
    }

    fig.update_layout(**layout_config)

    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


def plot_correlation_pairs(
    data: pd.DataFrame,
    columns: Optional[List[str]] = None,
    n_top: int = 10,
    method: str = "pearson",
    title: Optional[str] = None,
    height: int = 500,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Show top correlated feature pairs as a horizontal bar chart.

    Parameters
    ----------
    data : pd.DataFrame
        Input data. Non-numeric columns are automatically excluded.
    columns : list of str, optional
        Columns to include. If None, all numeric columns are used.
    n_top : int, default=10
        Number of top-correlated pairs to display.
    method : str, default='pearson'
        Correlation method: 'pearson', 'spearman', or 'kendall'.
    title : str, optional
        Plot title.
    height : int, default=500
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.
    theme : str, default='emerald_dark'
        Theme to apply.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly horizontal bar chart.

    Examples
    --------
    >>> import pandas as pd
    >>> from py_visualize import plot_correlation_pairs
    >>> df = pd.DataFrame({'a': [1,2,3], 'b': [3,2,1], 'c': [1,3,2]})
    >>> fig = plot_correlation_pairs(df, n_top=3)
    >>> fig.show()
    """
    numeric_df = _select_numeric(data, columns)

    if numeric_df.shape[1] < 2:
        raise ValueError("At least 2 numeric columns are required for pairwise correlations.")

    corr = numeric_df.corr(method=method)

    # Extract unique pairs from the lower triangle
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append((cols[i], cols[j], corr.iloc[i, j]))

    # Sort by absolute correlation descending
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    top_pairs = pairs[:n_top]

    # Build bar chart data (reverse so highest appears at top)
    top_pairs = top_pairs[::-1]
    pair_labels = [f"{a} vs {b}" for a, b, _ in top_pairs]
    corr_values = [c for _, _, c in top_pairs]

    from py_visualize.themes import get_theme_colors

    colors = get_theme_colors(theme)
    bar_colors = [
        colors.get("success", "#10b981") if v >= 0 else colors.get("critical", "#ef4444")
        for v in corr_values
    ]

    fig = go.Figure(
        data=go.Bar(
            x=corr_values,
            y=pair_labels,
            orientation="h",
            marker_color=bar_colors,
            hovertemplate="%{y}<br>Correlation: %{x:.3f}<extra></extra>",
        )
    )

    layout_config = {
        "title": title or f"Top {min(n_top, len(pairs))} Correlated Pairs ({method.title()})",
        "xaxis_title": "Correlation",
        "yaxis_title": "",
        "height": height,
        "xaxis": dict(range=[-1.05, 1.05]),
    }

    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    from py_visualize.themes import apply_theme

    fig = apply_theme(fig, theme)

    return fig


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _select_numeric(data: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Select numeric columns from DataFrame, optionally filtered by *columns*."""
    if columns is not None:
        missing = set(columns) - set(data.columns)
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")
        subset = data[columns]
    else:
        subset = data

    return subset.select_dtypes(include="number")


def _cluster_order(corr: pd.DataFrame) -> List[int]:
    """Return column order from hierarchical clustering of correlation matrix."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    # Convert correlation to distance (1 - |corr|)
    dist = 1 - corr.abs().values
    np.fill_diagonal(dist, 0)
    # Ensure symmetry for squareform
    dist = (dist + dist.T) / 2
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    return list(leaves_list(Z))


def _build_annotations(z: np.ndarray, threshold: Optional[float]) -> List[List[str]]:
    """Build annotation text matrix for heatmap cells."""
    n = z.shape[0]
    text = []
    for i in range(n):
        row = []
        for j in range(n):
            val = z[i, j]
            if np.isnan(val):
                row.append("")
            elif threshold is not None and abs(val) >= threshold:
                row.append(f"<b>{val:.2f}</b>")
            else:
                row.append(f"{val:.2f}")
        text.append(row)
    return text
