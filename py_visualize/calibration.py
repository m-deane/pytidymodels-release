"""Calibration plots for quantile forecasts: PIT histogram and reliability diagram."""

from typing import Optional, Sequence

import plotly.graph_objects as go

from py_yardstick.forecast_eval import pit_histogram, reliability_data


def plot_calibration(
    truth,
    quantile_preds,
    alphas: Optional[Sequence[float]] = None,
    plot_type: str = "reliability",
    bins: int = 10,
    title: Optional[str] = None,
    theme: str = "emerald_dark",
    height: int = 450,
) -> go.Figure:
    """Plot quantile-forecast calibration.

    Parameters
    ----------
    truth : array-like
        Realised values.
    quantile_preds : DataFrame
        Quantile forecasts, columns ``.pred_qXX`` (or pass ``alphas``).
    plot_type : {"reliability", "pit"}
        ``reliability``: observed frequency vs nominal level with the diagonal.
        ``pit``: PIT histogram with the uniform reference line.
    """
    if plot_type not in ("reliability", "pit"):
        raise ValueError("plot_type must be 'reliability' or 'pit'")
    fig = go.Figure()
    if plot_type == "reliability":
        d = reliability_data(truth, quantile_preds, alphas)
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line=dict(dash="dash"))
        )
        fig.add_trace(
            go.Scatter(x=d["nominal"], y=d["observed"], mode="lines+markers", name="observed")
        )
        fig.update_layout(xaxis_title="Nominal level", yaxis_title="Observed frequency")
        default_title = "Reliability diagram"
    else:
        d = pit_histogram(truth, quantile_preds, alphas, bins=bins)
        centers = (d["bin_lower"] + d["bin_upper"]) / 2
        fig.add_trace(go.Bar(x=centers, y=d["density"], name="PIT density"))
        fig.add_hline(y=1.0, line_dash="dash")
        fig.update_layout(xaxis_title="PIT", yaxis_title="Density")
        default_title = "PIT histogram"
    fig.update_layout(title=title or default_title, height=height)
    try:
        from .themes import apply_theme

        fig = apply_theme(fig, theme)
    except Exception:
        pass
    return fig
