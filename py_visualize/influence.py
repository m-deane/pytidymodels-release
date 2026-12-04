"""Influence plot (leverage vs externally studentized residual, sized by Cook's D).

The Python counterpart of R's ``car::influencePlot`` /
``performance::check_outliers`` visual for linear models.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from py_parsnip.utils.influence import (
    INFLUENCE_COLUMNS,
    _resolve_outputs,
    _threshold,
)


def plot_influence(
    fit: Any,
    cooks_threshold="4/n",
    resid_threshold: Optional[float] = 3.0,
    leverage_threshold="2p/n",
    title: Optional[str] = None,
    height: int = 550,
    width: Optional[int] = None,
    max_bubble_size: float = 40.0,
    theme: str = "emerald_dark",
) -> go.Figure:
    """Leverage vs externally studentized residual bubble plot.

    Each training observation is a point at ``(leverage, student_resid)`` with
    marker area proportional to Cook's distance. Rows exceeding the Cook's D
    or studentized-residual thresholds (see ``influence_outliers``) are drawn
    in a separate "Flagged" trace. Reference lines mark ``±resid_threshold``
    and the leverage cut-off (default ``2p/n``).

    Args:
        fit: ModelFit / WorkflowFit from ``linear_reg`` (statsmodels/sklearn)
            or ``glm`` (statsmodels), or its ``extract_outputs()[0]`` frame.
        cooks_threshold: number or ``"k/n"`` string; ``None`` disables.
        resid_threshold: absolute studentized residual cut-off; ``None`` disables.
        leverage_threshold: number or ``"kp/n"`` string for the vertical
            reference line; ``None`` hides it (not used for flagging).
        title, height, width, theme: layout options.
        max_bubble_size: marker diameter (px) of the largest Cook's D.

    Returns:
        plotly ``go.Figure``.
    """
    outputs = _resolve_outputs(fit)
    if "split" in outputs.columns:
        train = outputs[outputs["split"] == "train"]
    else:
        train = outputs
    train = train.dropna(subset=["leverage"]).copy()

    n = len(train)
    p = float(train["leverage"].sum())
    c_thr = _threshold(cooks_threshold, n, p, "cooks_threshold")
    l_thr = _threshold(leverage_threshold, n, p, "leverage_threshold")
    r_thr = np.inf if resid_threshold is None else float(resid_threshold)

    cooks = train["cooks_d"].fillna(0.0).clip(lower=0.0).to_numpy()
    max_c = float(cooks.max()) if cooks.size and cooks.max() > 0 else 1.0
    sizes = 6.0 + (max_bubble_size - 6.0) * np.sqrt(cooks / max_c)
    train["_size"] = sizes
    flagged_mask = (train["cooks_d"] > c_thr) | (train["student_resid"].abs() > r_thr)

    def _hover(df: pd.DataFrame) -> list:
        return [
            f"row {idx}<br>leverage={lev:.4f}<br>student_resid={sr:.3f}"
            f"<br>Cook's D={cd:.4f}<br>actual={a:.4g}<br>fitted={f:.4g}"
            for idx, lev, sr, cd, a, f in zip(
                df.index,
                df["leverage"],
                df["student_resid"],
                df["cooks_d"],
                df.get("actuals", pd.Series(np.nan, index=df.index)),
                df.get("fitted", pd.Series(np.nan, index=df.index)),
            )
        ]

    fig = go.Figure()
    for label, sub, color in (
        ("Observations", train[~flagged_mask], "#10b981"),
        ("Flagged (Cook's D / |resid|)", train[flagged_mask], "#ef4444"),
    ):
        fig.add_trace(
            go.Scatter(
                x=sub["leverage"].to_numpy(),
                y=sub["student_resid"].to_numpy(),
                mode="markers",
                name=label,
                marker=dict(
                    size=sub["_size"].to_numpy(),
                    color=color,
                    opacity=0.7,
                    line=dict(width=1, color="rgba(0,0,0,0.4)"),
                ),
                text=_hover(sub),
                hoverinfo="text",
                customdata=np.asarray(sub.index),
            )
        )

    if np.isfinite(r_thr):
        for y in (r_thr, -r_thr):
            fig.add_hline(y=y, line_dash="dash", line_color="#9ca3af", opacity=0.8)
    fig.add_hline(y=0, line_color="#6b7280", opacity=0.5)
    if np.isfinite(l_thr):
        fig.add_vline(x=l_thr, line_dash="dot", line_color="#9ca3af", opacity=0.8)

    fig.update_layout(
        title=title or "Influence plot (bubble area ~ Cook's distance)",
        xaxis_title="Leverage (hat value)",
        yaxis_title="Studentized residual (external)",
        height=height,
        width=width,
        hovermode="closest",
    )

    from py_visualize.themes import apply_theme

    return apply_theme(fig, theme)


__all__ = ["plot_influence", "INFLUENCE_COLUMNS"]
