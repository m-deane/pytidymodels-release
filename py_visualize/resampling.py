"""
Cross-validation split visualizations for py_rsample resamplers.

Renders the same one-subplot-per-fold, train/test-colored faceted chart that
``py_backtest.visualizations.backtest_plots.plot_vintage_cv_folds`` uses for
``VintageCV``, adapted for py_rsample's own splitters — ``time_series_cv()``
and ``vfold_cv()`` — which return an iterable of ``RSplit`` objects with no
vintage/as-of date of their own.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from py_visualize.themes import apply_theme


def plot_cv_splits(
    splits: Iterable[Any],
    target_col: Optional[str] = None,
    date_col: Optional[str] = None,
    max_folds: Optional[int] = None,
    height_per_fold: int = 150,
    train_color: str = "#10b981",
    test_color: str = "#ef4444",
    boundary_line_color: str = "#f59e0b",
    theme: str = "emerald_dark",
    title: Optional[str] = None,
) -> go.Figure:
    """Faceted train/test plot of py_rsample CV folds (one subplot per fold).

    Accepts the output of ``py_rsample``'s ``time_series_cv()`` /
    ``vfold_cv()`` (a ``TimeSeriesCV``/``VFoldCV``, or any iterable of
    ``RSplit`` objects) and renders one subplot per fold, colouring training
    rows and testing rows differently — the same visual contract as
    ``py_backtest.plot_vintage_cv_folds()``, generalised to splitters that
    have no as-of/vintage date.

    When a datetime column is available (explicit *date_col*, or the first
    auto-detected datetime column), each fold is drawn as a line + markers
    series against calendar time, and a dashed vertical line marks the
    train/test boundary (the first test-set date) — mirroring
    ``plot_vintage_cv_folds``'s vintage-date line. When no datetime column
    is available (e.g. ``vfold_cv()`` on non-time-indexed data), the split's
    original row positions are used as the x-axis and points are drawn as
    unconnected markers, since fold membership need not be contiguous.

    Parameters
    ----------
    splits : iterable of RSplit
        The output of ``time_series_cv()`` / ``vfold_cv()`` (or any
        iterable of ``RSplit`` objects, e.g. a plain list of splits).
    target_col : str, optional
        Numeric column to plot on the y-axis. If ``None``, auto-detects the
        first numeric column (excluding the resolved date column).
    date_col : str, optional
        Datetime column to plot on the x-axis. If ``None``, auto-detects the
        first datetime column in the training data of the first fold.
    max_folds : int, optional
        Maximum number of folds to display. ``None`` (default) shows all.
    height_per_fold : int, default=150
        Pixel height allocated to each fold's subplot row.
    train_color : str, default="#10b981"
        Colour for training observations.
    test_color : str, default="#ef4444"
        Colour for testing observations.
    boundary_line_color : str, default="#f59e0b"
        Colour for the train/test boundary line (only drawn when a datetime
        column is available).
    theme : str, default="emerald_dark"
        Visual theme.
    title : str, optional
        Overall figure title. Defaults to
        ``"Cross-Validation Fold Structure (<n> folds)"``.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with one subplot per fold.

    Raises
    ------
    ValueError
        If *splits* contains no folds, if *target_col*/*date_col* are given
        but not found in the fold data, or if no numeric target column can
        be resolved automatically.

    Examples
    --------
    >>> from py_rsample import time_series_cv
    >>> from py_visualize import plot_cv_splits
    >>> cv = time_series_cv(df, date_column="date", initial="2 years", assess="3 months")
    >>> fig = plot_cv_splits(cv, target_col="sales")
    >>> fig.show()

    >>> from py_rsample import vfold_cv
    >>> folds = vfold_cv(df, v=5)
    >>> fig = plot_cv_splits(folds, target_col="y")
    """
    folds = list(splits)
    if max_folds is not None:
        folds = folds[:max_folds]
    n_folds = len(folds)
    if n_folds == 0:
        raise ValueError("splits contains no folds to plot.")

    first_train = folds[0].training()

    if date_col is not None and date_col not in first_train.columns:
        raise ValueError(
            f"date_col {date_col!r} not found in data. "
            f"Available columns: {list(first_train.columns)}"
        )
    resolved_date_col = date_col or _auto_detect_date_col(first_train)

    if target_col is not None and target_col not in first_train.columns:
        raise ValueError(
            f"target_col {target_col!r} not found in data. "
            f"Available columns: {list(first_train.columns)}"
        )
    resolved_target_col = target_col or _auto_detect_target_col(first_train, resolved_date_col)
    if resolved_target_col is None:
        raise ValueError("No numeric target column found to plot. Pass target_col= explicitly.")

    subplot_titles = []
    for fold in folds:
        split_id = getattr(fold.split, "id", "Fold")
        n_train = len(fold.split.in_id)
        n_test = len(fold.split.out_id)
        subplot_titles.append(f"{split_id} — train={n_train}, test={n_test}")

    fig = make_subplots(
        rows=n_folds,
        cols=1,
        shared_xaxes=resolved_date_col is not None,
        vertical_spacing=0.02,
        subplot_titles=subplot_titles,
    )

    for i, fold in enumerate(folds):
        row = i + 1
        train = fold.training()
        test = fold.testing()

        if resolved_date_col is not None:
            train = train.copy()
            test = test.copy()
            train[resolved_date_col] = pd.to_datetime(train[resolved_date_col], errors="coerce")
            test[resolved_date_col] = pd.to_datetime(test[resolved_date_col], errors="coerce")
            train = train.sort_values(resolved_date_col)
            test = test.sort_values(resolved_date_col)
            x_train = train[resolved_date_col]
            x_test = test[resolved_date_col]
            mode = "lines+markers"
        else:
            x_train = fold.split.in_id
            x_test = fold.split.out_id
            mode = "markers"

        y_train = train[resolved_target_col]
        y_test = test[resolved_target_col]

        fig.add_trace(
            go.Scatter(
                x=x_train,
                y=y_train,
                mode=mode,
                name="Train",
                legendgroup="train",
                showlegend=(i == 0),
                line=dict(color=train_color, width=1.5),
                marker=dict(size=5, color=train_color),
                hovertemplate=(
                    f"Fold {row} Train<br>%{{x}}<br>"
                    f"{resolved_target_col}: %{{y:.3f}}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=x_test,
                y=y_test,
                mode=mode,
                name="Test",
                legendgroup="test",
                showlegend=(i == 0),
                line=dict(color=test_color, width=1.5),
                marker=dict(size=5, color=test_color),
                hovertemplate=(
                    f"Fold {row} Test<br>%{{x}}<br>"
                    f"{resolved_target_col}: %{{y:.3f}}<extra></extra>"
                ),
            ),
            row=row,
            col=1,
        )

        if resolved_date_col is not None and len(x_test) > 0:
            fig.add_vline(
                x=x_test.iloc[0],
                line_dash="dash",
                line_color=boundary_line_color,
                line_width=1,
                row=row,
                col=1,
            )

    total_height = max(300, height_per_fold * n_folds + 80)
    fig.update_layout(
        height=total_height,
        title=title or f"Cross-Validation Fold Structure ({n_folds} folds)",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        margin=dict(l=60, r=30, t=80, b=40),
    )

    xaxis_title = resolved_date_col if resolved_date_col is not None else "Row index"
    fig.update_xaxes(title_text=xaxis_title, row=n_folds, col=1)

    return apply_theme(fig, theme)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _auto_detect_date_col(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    return None


def _auto_detect_target_col(df: pd.DataFrame, exclude_col: Optional[str]) -> Optional[str]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if exclude_col in numeric_cols:
        numeric_cols.remove(exclude_col)
    return numeric_cols[0] if numeric_cols else None
