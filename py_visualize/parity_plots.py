"""R-parity diagnostic plots (predicted vs observed, lag-1 residuals, multi-model residuals).

Mirrors the auditor package's ``plot_prediction``, ``plot_autocorrelation``,
``plot_residual_boxplot`` and ``plot_residual_density``. Colours come from
:mod:`py_visualize.themes`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from py_yardstick.residual_stats import residual_lag1

from .themes import apply_theme, get_theme_colors

__all__ = [
    "plot_prediction",
    "plot_residual_lag1",
    "plot_residual_boxplot",
    "plot_residual_density",
]

_VALID_SPLITS = ("train", "test", "all")
_PRED_META = {".pred", ".row", ".resample", ".config", "wflow_id", "id", "split", ".iter"}


def _palette(theme: str) -> list:
    c = get_theme_colors(theme)
    keys = ("primary", "secondary", "critical", "minor", "moderate", "success", "warning")
    seen, out = set(), []
    for k in keys:
        v = c.get(k)
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out or ["#10b981"]


def _ref_color(theme: str) -> str:
    c = get_theme_colors(theme)
    return c.get("text_muted", c.get("minor", "gray"))


def _check_split(split: str) -> None:
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {list(_VALID_SPLITS)!r}, got {split!r}")


def _from_fit(fit, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Return (actual, fitted) arrays from a fit's ``extract_outputs()``."""
    outputs, _, _ = fit.extract_outputs()
    sel = outputs if split == "all" else outputs[outputs["split"] == split]
    if len(sel) == 0:
        if split == "test":
            raise ValueError(
                "No test-split data found in fit outputs. "
                "Call fit.evaluate(test_data) before using split='test'."
            )
        raise ValueError(f"No data found for split={split!r}")
    return sel["actuals"].to_numpy(dtype=float), sel["fitted"].to_numpy(dtype=float)


def _from_frame(df: pd.DataFrame, split: str, truth_col, pred_col) -> Tuple[np.ndarray, np.ndarray]:
    """Return (truth, estimate) from a predictions frame."""
    if "actuals" in df.columns and "fitted" in df.columns and truth_col is None:
        t_col, p_col = "actuals", pred_col or "fitted"
    else:
        if truth_col is None:
            cands = [c for c in df.columns if c not in _PRED_META]
            raise ValueError(
                "truth_col is required for a predictions frame without 'actuals'/'fitted' "
                f"columns; candidate columns: {cands}"
            )
        t_col = truth_col
        p_col = pred_col or (".pred" if ".pred" in df.columns else "fitted")
    for c in (t_col, p_col):
        if c not in df.columns:
            raise ValueError(f"column {c!r} not found in predictions frame")
    sub = df
    if "split" in df.columns and split != "all":
        sub = df[df["split"] == split]
        if len(sub) == 0:
            raise ValueError(f"No data found for split={split!r}")
    return sub[t_col].to_numpy(dtype=float), sub[p_col].to_numpy(dtype=float)


def _single(obj, split, truth_col, pred_col) -> Tuple[np.ndarray, np.ndarray]:
    _check_split(split)
    if isinstance(obj, pd.DataFrame):
        return _from_frame(obj, split, truth_col, pred_col)
    if hasattr(obj, "extract_outputs"):
        return _from_fit(obj, split)
    raise TypeError(
        f"Expected a fit with extract_outputs() or a predictions DataFrame, got {type(obj).__name__}"
    )


def _models(models, split, truth_col, pred_col) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Normalise several-model inputs to ``{name: (truth, estimate)}``."""
    _check_split(split)
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if hasattr(models, "collect_predictions") and hasattr(models, "results"):
        preds = models.collect_predictions()
        if "wflow_id" not in preds.columns:
            raise ValueError("WorkflowSet predictions lack a 'wflow_id' column")
        if truth_col is None:
            cands = [c for c in preds.columns if c not in _PRED_META]
            raise ValueError(
                f"truth_col is required for WorkflowSet results; candidate columns: {cands}"
            )
        for wid, g in preds.groupby("wflow_id", sort=False):
            out[str(wid)] = _from_frame(g, "all", truth_col, pred_col)
    elif isinstance(models, dict):
        for name, obj in models.items():
            out[str(name)] = _single(obj, split, truth_col, pred_col)
    elif isinstance(models, (list, tuple)):
        for i, obj in enumerate(models):
            name = getattr(obj, "model_name", None) or f"model_{i + 1}"
            name = str(name)
            if name in out:
                name = f"{name}_{i + 1}"
            out[name] = _single(obj, split, truth_col, pred_col)
    else:
        out["model"] = _single(models, split, truth_col, pred_col)
    if not out:
        raise ValueError("no models supplied")
    return out


def _finish(fig, title, xlab, ylab, theme, height, width=None):
    fig.update_layout(title=title, xaxis_title=xlab, yaxis_title=ylab, height=height)
    if width is not None:
        fig.update_layout(width=width)
    return apply_theme(fig, theme)


def plot_prediction(
    fit,
    split: str = "train",
    truth_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 500,
    width: Optional[int] = None,
) -> go.Figure:
    """Predicted vs observed scatter with a 45-degree reference line.

    Parity with the auditor package's ``plot_prediction``.

    Parameters
    ----------
    fit : WorkflowFit, ModelFit or pandas.DataFrame
        A fit exposing ``extract_outputs()`` (uses ``actuals`` / ``fitted``),
        or a predictions frame.
    split : {"train", "test", "all"}, default "train"
        Which split to plot; as in :func:`py_visualize.plot_residuals`. For a
        frame without a ``split`` column all rows are used.
    truth_col, pred_col : str, optional
        Column names for a predictions frame. ``truth_col`` is required unless
        the frame has ``actuals`` / ``fitted`` columns; ``pred_col`` defaults
        to ``.pred`` (or ``fitted``).
    title, theme, height, width
        Layout options.

    Returns
    -------
    plotly.graph_objects.Figure
        Trace 0 is the marker scatter (x observed, y predicted); a dashed
        ``y = x`` line spans the joint data range.

    Raises
    ------
    ValueError
        If ``split`` is invalid or empty for the fit.
    """
    y, p = _single(fit, split, truth_col, pred_col)
    pal = _palette(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y,
            y=p,
            mode="markers",
            name="Predictions",
            marker=dict(size=6, color=pal[0]),
            hovertemplate="Observed: %{x:.3f}<br>Predicted: %{y:.3f}<extra></extra>",
        )
    )
    both = np.concatenate([y, p])
    both = both[np.isfinite(both)]
    lo, hi = (float(both.min()), float(both.max())) if both.size else (0.0, 1.0)
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="y = x",
            line=dict(dash="dash", color=_ref_color(theme)),
        )
    )
    return _finish(
        fig,
        title or f"Predicted vs observed ({split})",
        "Observed",
        "Predicted",
        theme,
        height,
        width,
    )


def plot_residual_lag1(
    fit,
    split: str = "train",
    truth_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 500,
    width: Optional[int] = None,
) -> go.Figure:
    """Scatter of each residual against the previous one (lag-1).

    Parity with the auditor package's ``plot_autocorrelation``. Uses
    :func:`py_yardstick.residual_stats.residual_lag1`; the lag-1 correlation is
    shown in the title.

    Parameters
    ----------
    fit : WorkflowFit, ModelFit, pandas.DataFrame, or array-like
        A fit / predictions frame (as in :func:`plot_prediction`), or a raw
        residual sequence in time order.
    split : {"train", "test", "all"}, default "train"
        Split to use for a fit or frame.
    truth_col, pred_col : str, optional
        Column names for a predictions frame.
    title, theme, height, width
        Layout options.

    Returns
    -------
    plotly.graph_objects.Figure
        Trace 0 is the scatter (x residual at t-1, y residual at t); a
        least-squares line is added when at least three pairs exist.
    """
    if isinstance(fit, pd.DataFrame) or hasattr(fit, "extract_outputs"):
        t, e = _single(fit, split, truth_col, pred_col)
        resid = t - e
        if hasattr(fit, "extract_outputs"):
            outputs, _, _ = fit.extract_outputs()
            sel = outputs if split == "all" else outputs[outputs["split"] == split]
            resid = sel["residuals"].to_numpy(dtype=float)
    else:
        _check_split(split)
        resid = np.asarray(fit, dtype=float)
    d = residual_lag1(resid)
    pal = _palette(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["resid_lag1"],
            y=d["resid"],
            mode="markers",
            name="Residuals",
            marker=dict(size=6, color=pal[0]),
            hovertemplate="Residual t-1: %{x:.3f}<br>Residual t: %{y:.3f}<extra></extra>",
        )
    )
    corr = float("nan")
    if len(d) >= 3 and d["resid_lag1"].std() > 0 and d["resid"].std() > 0:
        corr = float(np.corrcoef(d["resid_lag1"], d["resid"])[0, 1])
        slope, icpt = np.polyfit(d["resid_lag1"], d["resid"], 1)
        xs = np.array([d["resid_lag1"].min(), d["resid_lag1"].max()])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=icpt + slope * xs,
                mode="lines",
                name="OLS fit",
                line=dict(dash="dash", color=_ref_color(theme)),
            )
        )
    default = "Residual lag-1 scatter" + (f" (r = {corr:.3f})" if np.isfinite(corr) else "")
    return _finish(fig, title or default, "Residual (t-1)", "Residual (t)", theme, height, width)


def plot_residual_boxplot(
    models,
    split: str = "train",
    truth_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
    width: Optional[int] = None,
) -> go.Figure:
    """Boxplot of absolute residuals, one box per model.

    Parity with the auditor package's ``plot_residual_boxplot``.

    Parameters
    ----------
    models : dict, list, fit, or WorkflowSetResults
        ``{name: fit_or_frame}``, a list of fits (named by ``model_name`` or
        ``model_<i>``), a single fit, or a ``WorkflowSetResults`` (predictions
        from ``collect_predictions()``, grouped by ``wflow_id``; needs
        ``truth_col``).
    split : {"train", "test", "all"}, default "train"
        Split for fits and frames (ignored for WorkflowSet results).
    truth_col, pred_col : str, optional
        Column names for frames / WorkflowSet predictions.
    title, theme, height, width
        Layout options.

    Returns
    -------
    plotly.graph_objects.Figure
        One ``Box`` trace per model, ``y`` = ``|truth - estimate|``.
    """
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, (t, e)) in enumerate(_models(models, split, truth_col, pred_col).items()):
        r = np.abs(t - e)
        r = r[np.isfinite(r)]
        fig.add_trace(go.Box(y=r, name=name, marker_color=pal[i % len(pal)], boxmean=True))
    return _finish(
        fig, title or "Absolute residuals by model", "Model", "|Residual|", theme, height, width
    )


def plot_residual_density(
    models,
    split: str = "train",
    truth_col: Optional[str] = None,
    pred_col: Optional[str] = None,
    n_points: int = 200,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
    width: Optional[int] = None,
) -> go.Figure:
    """Overlaid Gaussian-KDE residual densities, one curve per model.

    Parity with the auditor package's ``plot_residual_density``. Inputs are as
    in :func:`plot_residual_boxplot`.

    Parameters
    ----------
    models, split, truth_col, pred_col, title, theme, height, width
        See :func:`plot_residual_boxplot`.
    n_points : int, default 200
        Grid size for each density curve.

    Returns
    -------
    plotly.graph_objects.Figure
        One ``Scatter`` line trace per model; ``y`` is the density of
        ``truth - estimate`` on a shared grid.

    Raises
    ------
    ValueError
        If a model has fewer than two finite, non-constant residuals.
    """
    series = {}
    for name, (t, e) in _models(models, split, truth_col, pred_col).items():
        r = t - e
        r = r[np.isfinite(r)]
        if r.size < 2 or np.ptp(r) == 0:
            raise ValueError(
                f"model {name!r} has fewer than two distinct finite residuals; cannot estimate a density"
            )
        series[name] = r
    allr = np.concatenate(list(series.values()))
    pad = 0.15 * np.ptp(allr)
    grid = np.linspace(allr.min() - pad, allr.max() + pad, n_points)
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, r) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=gaussian_kde(r)(grid),
                mode="lines",
                name=name,
                line=dict(color=pal[i % len(pal)]),
                fill="tozeroy",
                opacity=0.6,
            )
        )
    return _finish(
        fig, title or "Residual density by model", "Residual", "Density", theme, height, width
    )
