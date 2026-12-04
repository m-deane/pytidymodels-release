"""
Panel / faceted EDA visualizations for multi-group time series.

Provides helper functions for exploratory data analysis on panel (grouped)
time series data — e.g. per-country or per-product series.  All functions
return interactive Plotly figures and accept the standard *theme* parameter.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from py_visualize.themes import apply_theme

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def plot_panel_eda(
    data: pd.DataFrame,
    date_col: str,
    target_col: str,
    group_col: str,
    metrics: List[str] = None,
    facet_by: Optional[str] = None,
    max_groups: int = 16,
    height_per_row: int = 200,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
    title: Optional[str] = None,
) -> go.Figure:
    """Faceted EDA grid: one panel per group showing the target series.

    Renders one subplot per group (e.g. per country) so you can quickly
    compare levels, trends, and seasonal patterns across all series in a
    panel dataset.  Optionally overlays simple summary statistics (rolling
    mean, rolling std, linear trend) as annotation traces.

    Parameters
    ----------
    data : pd.DataFrame
        Panel dataset in long format.  Must contain *date_col*, *target_col*,
        and *group_col*.
    date_col : str
        Column with dates or timestamps (will be coerced to ``datetime``).
    target_col : str
        Numeric column to plot (the series values).
    group_col : str
        Column that identifies each group (e.g. ``"country"``).
    metrics : list of str, optional
        Optional overlay metrics to add on each panel.  Supported values:

        - ``"mean"`` — horizontal dashed line at the group mean
        - ``"std"`` — shaded ±1 std band around the group mean
        - ``"trend"`` — OLS linear trend line
        - ``"rolling_mean"`` — 7-period centred rolling mean

        Defaults to ``["mean"]`` when omitted.
    facet_by : str, optional
        Reserved for future use (currently ignored; all groups are rendered
        in a single shared grid).
    max_groups : int, default 16
        Maximum number of groups to display.  If there are more unique
        groups in *group_col*, the function takes the *max_groups* groups
        with the most observations and emits a ``UserWarning``.
    height_per_row : int, default 200
        Height in pixels allocated to each subplot row.
    width : int, optional
        Total figure width.  If ``None`` Plotly chooses automatically.
    theme : str, default "emerald_dark"
        Visual theme (``"emerald_dark"``, ``"corporate"``, ``"academic"``,
        ``"minimal"``, ``"dark"``).
    title : str, optional
        Overall figure title.  Defaults to
        ``"Panel EDA: <target_col> by <group_col>"``.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with one subplot per group.

    Raises
    ------
    ValueError
        If *date_col*, *target_col*, or *group_col* are not found in *data*.
    ValueError
        If *target_col* is not numeric.

    Examples
    --------
    >>> import pandas as pd
    >>> from py_visualize import plot_panel_eda
    >>> df = pd.read_csv("refinery_margins.csv")
    >>> fig = plot_panel_eda(df, date_col="date", target_col="brent_cracking_nw_europe",
    ...                      group_col="country", metrics=["mean", "trend"])
    >>> fig.show()
    """
    # ---- Validate inputs ---------------------------------------------------
    for col in (date_col, target_col, group_col):
        if col not in data.columns:
            raise ValueError(
                f"Column {col!r} not found in data.  " f"Available columns: {list(data.columns)}"
            )

    if not pd.api.types.is_numeric_dtype(data[target_col]):
        raise ValueError(
            f"target_col {target_col!r} must be numeric; " f"got dtype {data[target_col].dtype}."
        )

    metrics = metrics if metrics is not None else ["mean"]
    _VALID_METRICS = {"mean", "std", "trend", "rolling_mean"}
    for m in metrics:
        if m not in _VALID_METRICS:
            raise ValueError(f"Unknown metric {m!r}. Supported: {sorted(_VALID_METRICS)}")

    # ---- Prepare data ------------------------------------------------------
    df = data.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values([group_col, date_col])

    groups_all = df[group_col].dropna().unique().tolist()

    if len(groups_all) > max_groups:
        warnings.warn(
            f"plot_panel_eda: {len(groups_all)} groups found but max_groups={max_groups}. "
            f"Showing the {max_groups} groups with most observations.",
            UserWarning,
            stacklevel=2,
        )
        group_counts = df[group_col].value_counts()
        groups = group_counts.head(max_groups).index.tolist()
    else:
        groups = groups_all

    n_groups = len(groups)
    if n_groups == 0:
        raise ValueError("No groups found in group_col after filtering.")

    # ---- Layout: ncols = min(4, n_groups), nrows calculated ----------------
    n_cols = min(4, n_groups)
    n_rows = int(np.ceil(n_groups / n_cols))
    total_height = max(300, height_per_row * n_rows)

    subplot_titles = [str(g) for g in groups]
    # Pad to fill grid
    subplot_titles += [""] * (n_rows * n_cols - n_groups)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
    )

    # Colour palette: rotate through emerald / amber / sky / rose
    _PALETTE = [
        "#10b981",  # emerald
        "#f59e0b",  # amber
        "#38bdf8",  # sky
        "#f43f5e",  # rose
        "#a78bfa",  # violet
        "#fb923c",  # orange
        "#34d399",  # green
        "#60a5fa",  # blue
    ]

    for idx, group in enumerate(groups):
        row = idx // n_cols + 1
        col = idx % n_cols + 1
        colour = _PALETTE[idx % len(_PALETTE)]

        gdf = df[df[group_col] == group].dropna(subset=[target_col])
        x = gdf[date_col]
        y = gdf[target_col]

        # Main series
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                line=dict(color=colour, width=1.5),
                name=str(group),
                showlegend=False,
                hovertemplate=(
                    f"{group_col}: {group}<br>"
                    f"{date_col}: %{{x}}<br>"
                    f"{target_col}: %{{y:.2f}}<extra></extra>"
                ),
            ),
            row=row,
            col=col,
        )

        if len(y) == 0:
            continue

        # Overlay metrics
        y_mean = float(y.mean())
        y_std = float(y.std(ddof=1)) if len(y) > 1 else 0.0

        if "mean" in metrics:
            fig.add_trace(
                go.Scatter(
                    x=[x.iloc[0], x.iloc[-1]],
                    y=[y_mean, y_mean],
                    mode="lines",
                    line=dict(color="#94a3b8", width=1, dash="dash"),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

        if "std" in metrics and y_std > 0:
            x_arr = list(x) + list(x)[::-1]
            y_upper = [y_mean + y_std] * len(x)
            y_lower = [y_mean - y_std] * len(x)
            y_fill = y_upper + y_lower[::-1]
            fig.add_trace(
                go.Scatter(
                    x=x_arr,
                    y=y_fill,
                    fill="toself",
                    fillcolor="rgba(148,163,184,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

        if "trend" in metrics and len(y) >= 3:
            try:
                x_num = np.arange(len(y), dtype=float)
                coeffs = np.polyfit(x_num, y.values, 1)
                y_trend = np.polyval(coeffs, x_num)
                fig.add_trace(
                    go.Scatter(
                        x=x,
                        y=y_trend,
                        mode="lines",
                        line=dict(color="#ef4444", width=1.5, dash="dot"),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=col,
                )
            except Exception:
                pass

        if "rolling_mean" in metrics and len(y) >= 7:
            window = min(7, len(y) // 3)
            rm = y.rolling(window, center=True, min_periods=1).mean()
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=rm,
                    mode="lines",
                    line=dict(color="#fbbf24", width=2),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row,
                col=col,
            )

    # ---- Layout ------------------------------------------------------------
    layout_cfg: dict = {
        "title": title or f"Panel EDA: {target_col} by {group_col}",
        "height": total_height,
        "showlegend": False,
        "margin": dict(t=80, b=40, l=40, r=20),
    }
    if width is not None:
        layout_cfg["width"] = width

    fig.update_layout(**layout_cfg)

    return apply_theme(fig, theme)


def plot_series_with_events(
    data: pd.DataFrame,
    date_col: str,
    value_col: str,
    event_columns: Union[str, List[str]],
    marker_symbol: str = "diamond",
    marker_size: int = 12,
    title: Optional[str] = None,
    height: int = 450,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Plot a single time series with event/holiday markers overlaid.

    Draws the series as a line and overlays a marker (diamonds by default,
    matching the "little diamonds" event-callout style) on every row where
    an event/holiday column is truthy — a non-null, non-zero, non-empty
    value.  Each event column gets its own colour and legend entry, so
    several event types (e.g. ``"holiday"`` and ``"promo"``) can be
    overlaid on the same series at once.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.  Must contain *date_col*, *value_col*, and every column
        named in *event_columns*.
    date_col : str
        Column with dates or timestamps (coerced to ``datetime``).
    value_col : str
        Numeric column to plot as the series.
    event_columns : str or list of str
        One or more columns flagging events.  A row counts as an event when
        its value in that column is non-null and "truthy": ``True`` for
        boolean columns, non-zero for numeric columns, and a non-empty
        string for text/object columns (e.g. holiday names).
    marker_symbol : str, default="diamond"
        Plotly marker symbol used for event markers.
    marker_size : int, default=12
        Marker size in pixels for event markers.
    title : str, optional
        Plot title.  Defaults to ``"<value_col> with Event Overlay"``.
    height : int, default=450
        Plot height in pixels.
    width : int, optional
        Plot width in pixels.  If ``None``, uses Plotly's default.
    theme : str, default="emerald_dark"
        Visual theme.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure: one line trace for the series plus one
        marker trace per event column.

    Raises
    ------
    ValueError
        If *date_col*, *value_col*, or any *event_columns* entry is not
        found in *data*; if *value_col* is not numeric; or if
        *event_columns* is empty.

    Examples
    --------
    >>> import pandas as pd
    >>> from py_visualize import plot_series_with_events
    >>> df = pd.read_csv("sales.csv")
    >>> fig = plot_series_with_events(df, date_col="date", value_col="sales",
    ...                               event_columns=["holiday", "promo"])
    >>> fig.show()
    """
    for col in (date_col, value_col):
        if col not in data.columns:
            raise ValueError(
                f"Column {col!r} not found in data. " f"Available columns: {list(data.columns)}"
            )

    if isinstance(event_columns, str):
        event_columns = [event_columns]
    if not event_columns:
        raise ValueError("event_columns must contain at least one column name.")

    missing_events = set(event_columns) - set(data.columns)
    if missing_events:
        raise ValueError(
            f"Event columns not found in data: {missing_events}. "
            f"Available columns: {list(data.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(data[value_col]):
        raise ValueError(
            f"value_col {value_col!r} must be numeric; got dtype {data[value_col].dtype}."
        )

    df = data.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values(date_col)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df[date_col],
            y=df[value_col],
            mode="lines",
            name=value_col,
            line=dict(color="#10b981", width=1.5),
            hovertemplate=(f"{date_col}: %{{x}}<br>{value_col}: %{{y:.3f}}<extra></extra>"),
        )
    )

    _EVENT_PALETTE = [
        "#f59e0b",  # amber
        "#f43f5e",  # rose
        "#a78bfa",  # violet
        "#38bdf8",  # sky
        "#fb923c",  # orange
        "#facc15",  # yellow
    ]

    for idx, event_col in enumerate(event_columns):
        mask = _event_mask(df[event_col])
        if not mask.any():
            continue
        ev = df.loc[mask]
        color = _EVENT_PALETTE[idx % len(_EVENT_PALETTE)]
        # pandas 3 StringDtype stores values as an ArrowStringArray, whose
        # reshape() raises NotImplementedError. Build a plain object column
        # so Plotly customdata stays 2-D on pandas 2 and 3.
        labels = np.asarray(ev[event_col].astype(str).tolist(), dtype=object).reshape(-1, 1)

        fig.add_trace(
            go.Scatter(
                x=ev[date_col],
                y=ev[value_col],
                mode="markers",
                name=event_col,
                marker=dict(
                    symbol=marker_symbol,
                    size=marker_size,
                    color=color,
                    line=dict(width=1, color="#0f172a"),
                ),
                customdata=labels,
                hovertemplate=(
                    f"{event_col}: %{{customdata[0]}}<br>"
                    f"{date_col}: %{{x}}<br>{value_col}: %{{y:.3f}}<extra></extra>"
                ),
            )
        )

    layout_config: dict = {
        "title": title or f"{value_col} with Event Overlay",
        "xaxis_title": date_col,
        "yaxis_title": value_col,
        "height": height,
        "hovermode": "closest",
    }
    if width is not None:
        layout_config["width"] = width

    fig.update_layout(**layout_config)

    return apply_theme(fig, theme)


def _event_mask(series: pd.Series) -> pd.Series:
    """Row-wise truthiness mask for an event/holiday flag column."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    # object-dtype columns can mix Python bools with real string values
    # (e.g. a holiday column encoded as False for "no event" and a string
    # event name otherwise: [False, False, "Christmas", False, ...]).
    # Any bool element must be judged by its own truthiness, not by
    # str(False) == "False", which is a non-empty (truthy) string -- that
    # would wrongly plot every False sentinel as an event. Classify
    # per-element instead of gating on "every non-null value is a bool".
    if series.dtype == object:
        return series.map(
            lambda v: (
                bool(v)
                if isinstance(v, (bool, np.bool_))
                else (not pd.isna(v) and str(v).strip() != "")
            )
        ).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        return series.notna() & (series != 0)
    return series.notna() & (series.astype(str).str.strip() != "")


def plot_panel_acf(
    data: pd.DataFrame,
    date_col: str,
    target_col: str,
    group_col: str,
    max_lags: int = 20,
    alpha: float = 0.05,
    max_groups: int = 9,
    height_per_row: int = 220,
    width: Optional[int] = None,
    theme: str = "emerald_dark",
    title: Optional[str] = None,
) -> go.Figure:
    """Faceted ACF grid: one ACF panel per group.

    Plots the Autocorrelation Function for each group in a panel dataset.
    Useful for quickly diagnosing whether different series share the same
    autocorrelation structure.

    Parameters
    ----------
    data : pd.DataFrame
        Panel dataset in long format.
    date_col : str
        Date/timestamp column (used to sort within group).
    target_col : str
        Numeric column whose ACF is computed.
    group_col : str
        Column that identifies each group.
    max_lags : int, default 20
        Maximum number of ACF lags to display per group.
    alpha : float, default 0.05
        Significance level for white-noise confidence bands.
    max_groups : int, default 9
        Maximum groups to display (3×3 grid by default).
    height_per_row : int, default 220
        Height in pixels per subplot row.
    width : int, optional
        Total figure width.
    theme : str, default "emerald_dark"
        Visual theme.
    title : str, optional
        Overall figure title.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive Plotly figure with one ACF subplot per group.

    Examples
    --------
    >>> fig = plot_panel_acf(df, date_col="date", target_col="sales",
    ...                      group_col="store_id", max_lags=15)
    >>> fig.show()
    """
    for col in (date_col, target_col, group_col):
        if col not in data.columns:
            raise ValueError(f"Column {col!r} not found in data.")

    try:
        from statsmodels.tsa.stattools import acf as sm_acf
        import scipy.stats as _stats
    except ImportError as exc:
        raise ImportError(
            "plot_panel_acf requires statsmodels and scipy. "
            "Install with: pip install statsmodels scipy"
        ) from exc

    df = data.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.sort_values([group_col, date_col])

    groups_all = df[group_col].dropna().unique().tolist()
    if len(groups_all) > max_groups:
        warnings.warn(
            f"plot_panel_acf: {len(groups_all)} groups found; showing top {max_groups}.",
            UserWarning,
            stacklevel=2,
        )
        groups = df[group_col].value_counts().head(max_groups).index.tolist()
    else:
        groups = groups_all

    n_groups = len(groups)
    if n_groups == 0:
        raise ValueError("No groups found in group_col after filtering.")

    n_cols = min(3, n_groups)
    n_rows = int(np.ceil(n_groups / n_cols))
    total_height = max(300, height_per_row * n_rows)

    subplot_titles = [str(g) for g in groups] + [""] * (n_rows * n_cols - n_groups)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    z = _stats.norm.ppf(1 - alpha / 2)

    for idx, group in enumerate(groups):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        gdf = df[df[group_col] == group].dropna(subset=[target_col])
        y_vals = gdf[target_col].values.astype(float)
        y_vals = y_vals[~np.isnan(y_vals)]
        n = len(y_vals)

        if n < 8:
            continue

        actual_lags = min(max_lags, n // 2 - 1)
        try:
            acf_vals, confint = sm_acf(y_vals, nlags=actual_lags, alpha=alpha)
        except Exception:
            continue

        lags = np.arange(len(acf_vals))
        wn_bound = z / np.sqrt(n)
        err_lower = acf_vals - confint[:, 0]
        err_upper = confint[:, 1] - acf_vals

        fig.add_trace(
            go.Bar(
                x=lags,
                y=acf_vals,
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_upper,
                    arrayminus=err_lower,
                    color="#94a3b8",
                    thickness=1,
                    width=3,
                ),
                marker_color="#10b981",
                showlegend=False,
                hovertemplate=f"{group}<br>Lag %{{x}}<br>ACF: %{{y:.4f}}<extra></extra>",
            ),
            row=row,
            col=col,
        )

        for sign, pos in ((1, "top right"), (-1, "bottom right")):
            fig.add_shape(
                type="line",
                x0=lags[0] - 0.5,
                x1=lags[-1] + 0.5,
                y0=sign * wn_bound,
                y1=sign * wn_bound,
                line=dict(color="#ef4444", dash="dash", width=1),
                row=row,
                col=col,
            )

    fig.update_layout(
        title=title or f"Per-Group ACF: {target_col}",
        height=total_height,
        showlegend=False,
        bargap=0.3,
        **({"width": width} if width is not None else {}),
    )

    return apply_theme(fig, theme)
