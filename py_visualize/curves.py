"""Plotly plots for curve-based evaluation (REC, RROC, half-normal, PR, gain, lift).

Each plot accepts one model (``estimate`` array) or several models as a dict
``{model_name: estimate}`` drawn as overlaid curves, auditor-style.
Colours come from :mod:`py_visualize.themes`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import plotly.graph_objects as go

from py_yardstick.curves import (
    ecdf_residuals,
    gain_curve,
    halfnormal,
    lift_curve,
    pr_curve,
    rec_curve,
    rroc_curve,
)

from .themes import apply_theme, get_theme_colors

__all__ = [
    "plot_rec",
    "plot_rroc",
    "plot_halfnormal",
    "plot_pr",
    "plot_gain",
    "plot_lift",
    "plot_ecdf_residuals",
]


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


def _models(estimate) -> Dict[str, Any]:
    if isinstance(estimate, dict):
        if not estimate:
            raise ValueError("estimate dict is empty")
        return dict(estimate)
    return {"model": estimate}


def _finish(fig: go.Figure, title: str, xlab: str, ylab: str, theme: str, height: int):
    fig.update_layout(title=title, xaxis_title=xlab, yaxis_title=ylab, height=height)
    return apply_theme(fig, theme)


def _reference_color(theme: str) -> str:
    return get_theme_colors(theme).get("text_muted", get_theme_colors(theme).get("minor", "gray"))


def plot_rec(
    truth,
    estimate,
    error: str = "absolute",
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Regression Error Characteristic curve(s); legend shows each model's AOC."""
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, est) in enumerate(_models(estimate).items()):
        d = rec_curve(truth, est, error=error)
        fig.add_trace(
            go.Scatter(
                x=d["tolerance"],
                y=d["accuracy"],
                mode="lines",
                line=dict(shape="hv", color=pal[i % len(pal)]),
                name=f"{name} (AOC={d.attrs['aoc']:.3g})",
            )
        )
    return _finish(
        fig, title or "REC curve", f"Tolerance ({error} error)", "Accuracy", theme, height
    )


def plot_rroc(
    truth,
    estimate,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Regression ROC curve(s) with each model's unshifted point marked."""
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, est) in enumerate(_models(estimate).items()):
        d = rroc_curve(truth, est)
        col = pal[i % len(pal)]
        fig.add_trace(
            go.Scatter(
                x=d["over"],
                y=d["under"],
                mode="lines",
                line=dict(color=col),
                name=f"{name} (AOC={d.attrs['aoc']:.3g})",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[d.attrs["over"]],
                y=[d.attrs["under"]],
                mode="markers",
                marker=dict(color=col, size=10),
                name=f"{name} (shift 0)",
                showlegend=False,
            )
        )
    return _finish(
        fig,
        title or "RROC curve",
        "Over-estimation (OVER)",
        "Under-estimation (UNDER)",
        theme,
        height,
    )


def plot_halfnormal(
    x,
    n_sim: int = 99,
    seed: Optional[int] = None,
    level: float = 0.95,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Half-normal plot with simulated envelope; ``x`` is residuals or a fit."""
    d = halfnormal(x, n_sim=n_sim, seed=seed, level=level)
    c = get_theme_colors(theme)
    pal = _palette(theme)
    ref = _reference_color(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["theoretical"],
            y=d["upper"],
            mode="lines",
            line=dict(color=ref, dash="dash"),
            name=f"envelope ({level:.0%})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["theoretical"],
            y=d["lower"],
            mode="lines",
            line=dict(color=ref, dash="dash"),
            showlegend=False,
            name="lower",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["theoretical"],
            y=d["median"],
            mode="lines",
            line=dict(color=ref),
            name="median",
        )
    )
    colors = np.where(d["inside"], pal[0], c.get("critical", "#ef4444"))
    fig.add_trace(
        go.Scatter(
            x=d["theoretical"],
            y=d["residual"],
            mode="markers",
            marker=dict(color=colors.tolist(), size=6),
            customdata=d["observation"],
            hovertemplate="obs %{customdata}<br>|r|=%{y:.3f}<extra></extra>",
            name=f"|{d.attrs['residual_type']} residual|",
        )
    )
    return _finish(
        fig,
        title or f"Half-normal plot (coverage {d.attrs['coverage']:.0%})",
        "Half-normal quantile",
        "|Residual|",
        theme,
        height,
    )


def plot_pr(
    truth,
    prob,
    positive_class=1,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Precision-recall curve(s); legend shows AUPRC, dashed line = prevalence."""
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, p) in enumerate(_models(prob).items()):
        d = pr_curve(truth, p, positive_class=positive_class)
        fig.add_trace(
            go.Scatter(
                x=d["recall"],
                y=d["precision"],
                mode="lines",
                line=dict(shape="vh", color=pal[i % len(pal)]),
                name=f"{name} (AUPRC={d.attrs['auprc']:.3f})",
            )
        )
    prevalence = float(np.mean(np.asarray(truth) == positive_class))
    fig.add_hline(y=prevalence, line_dash="dash", line_color=_reference_color(theme))
    fig.update_yaxes(range=[0, 1.05])
    return _finish(fig, title or "Precision-recall curve", "Recall", "Precision", theme, height)


def plot_gain(
    truth,
    estimate,
    positive_class=1,
    mode: str = "auto",
    n_bins: Optional[int] = None,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Cumulative gain chart with random (diagonal) and perfect reference lines."""
    pal = _palette(theme)
    ref = _reference_color(theme)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 100], y=[0, 100], mode="lines", line=dict(color=ref, dash="dash"), name="random"
        )
    )
    first = None
    for i, (name, est) in enumerate(_models(estimate).items()):
        d = gain_curve(truth, est, positive_class=positive_class, mode=mode, n_bins=n_bins)
        first = first if first is not None else d.attrs["mode"]
        fig.add_trace(
            go.Scatter(
                x=d["percent_tested"],
                y=d["percent_found"],
                mode="lines+markers" if n_bins else "lines",
                line=dict(color=pal[i % len(pal)]),
                name=name,
            )
        )
    # perfect ranking: rank by truth itself
    perfect = gain_curve(
        truth,
        truth if first == "regression" else (np.asarray(truth) == positive_class).astype(float),
        positive_class=1 if first == "classification" else positive_class,
        mode=first,
        n_bins=n_bins,
    )
    fig.add_trace(
        go.Scatter(
            x=perfect["percent_tested"],
            y=perfect["percent_found"],
            mode="lines",
            line=dict(color=ref, dash="dot"),
            name="perfect",
        )
    )
    ylab = "% of events found" if first == "classification" else "% of outcome total captured"
    return _finish(fig, title or "Cumulative gain", "% tested", ylab, theme, height)


def plot_lift(
    truth,
    estimate,
    positive_class=1,
    mode: str = "auto",
    n_bins: Optional[int] = 10,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Cumulative lift chart (default deciles) with the lift = 1 baseline."""
    pal = _palette(theme)
    fig = go.Figure()
    for i, (name, est) in enumerate(_models(estimate).items()):
        d = lift_curve(truth, est, positive_class=positive_class, mode=mode, n_bins=n_bins)
        fig.add_trace(
            go.Scatter(
                x=d["percent_tested"],
                y=d["lift"],
                mode="lines+markers" if n_bins else "lines",
                line=dict(color=pal[i % len(pal)]),
                name=name,
            )
        )
    fig.add_hline(y=1.0, line_dash="dash", line_color=_reference_color(theme))
    return _finish(fig, title or "Cumulative lift", "% tested", "Lift", theme, height)


def plot_ecdf_residuals(
    residuals,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Two-sided ECDF of residuals (negative and positive parts separately)."""
    d = ecdf_residuals(residuals)
    pal = _palette(theme)
    fig = go.Figure()
    for i, sign in enumerate(("negative", "positive")):
        part = d[d["sign"] == sign]
        if part.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=part["residual"],
                y=part["ecdf"],
                mode="lines",
                line=dict(shape="hv", color=pal[i % len(pal)]),
                name=f"{sign} residuals",
            )
        )
    return _finish(fig, title or "Two-sided residual ECDF", "Residual", "ECDF", theme, height)
