"""Assessment and Bayesian visualization for signal evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from py_signals.visualization.config import (
    SIGNAL_STRENGTH_COLORS,
    PlotFigure,
    check_backend,
)

if TYPE_CHECKING:
    from py_signals.analysis.bayesian import BetaPosterior, CalibrationReport
    from py_signals.assessment.signal_assessor import AssessmentResult


# ---------------------------------------------------------------------------
# plot_convergence_outcomes
# ---------------------------------------------------------------------------


def plot_convergence_outcomes(
    posterior: BetaPosterior,
    *,
    credible_interval: float = 0.95,
    show_prior: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot the Beta posterior over convergence probability with observed outcomes.

    Renders a probability density curve for the Beta posterior together with
    a bar summary of observed successes (converged) and failures (not converged),
    and shades the credible interval.

    Parameters
    ----------
    posterior : BetaPosterior
        Posterior returned by :func:`~py_signals.analysis.bayesian.posterior_convergence_probability`.
    credible_interval : float, default 0.95
        Coverage of the shaded credible interval (e.g. 0.95 for 95%).
    show_prior : bool, default True
        Overlay the Beta(1,1) uniform prior for comparison.
    title : str, optional
        Plot title.
    figsize : tuple[float, float], optional
        Figure size.
    backend : str, optional
        ``"matplotlib"`` or ``"plotly"``.

    Returns
    -------
    matplotlib.figure.Figure or plotly Figure

    Examples
    --------
    >>> posterior = posterior_convergence_probability(panel, horizon=3)
    >>> plot_convergence_outcomes(posterior)
    """
    backend = check_backend(backend)
    if figsize is None:
        figsize = (8, 5)
    if title is None:
        title = f"Convergence Probability Posterior (M+{posterior.horizon})"

    # Compute posterior density curve
    x = np.linspace(0, 1, 300)
    try:
        from scipy.stats import beta as scipy_beta

        y_post = scipy_beta.pdf(x, posterior.alpha, posterior.beta_param)
        y_prior = scipy_beta.pdf(x, 1.0, 1.0) if show_prior else None
        ci_lo, ci_hi = posterior.credible_interval(credible_interval)
        has_scipy = True
    except ImportError:
        y_post = None
        y_prior = None
        ci_lo = ci_hi = None
        has_scipy = False

    # Outcome counts
    successes = posterior.alpha - 1.0  # subtract prior
    failures = posterior.beta_param - 1.0

    if backend == "matplotlib":
        return _plot_outcomes_matplotlib(
            x=x,
            y_post=y_post,
            y_prior=y_prior,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            credible_interval=credible_interval,
            successes=successes,
            failures=failures,
            posterior=posterior,
            has_scipy=has_scipy,
            title=title,
            figsize=figsize,
        )
    else:
        return _plot_outcomes_plotly(
            x=x,
            y_post=y_post,
            y_prior=y_prior,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            credible_interval=credible_interval,
            successes=successes,
            failures=failures,
            posterior=posterior,
            has_scipy=has_scipy,
            title=title,
        )


def _plot_outcomes_matplotlib(
    x,
    y_post,
    y_prior,
    ci_lo,
    ci_hi,
    credible_interval,
    successes,
    failures,
    posterior,
    has_scipy,
    title,
    figsize,
):
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import apply_style

    apply_style()

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: posterior density
    ax_pdf = axes[0]
    if has_scipy and y_post is not None:
        ax_pdf.plot(x, y_post, color="#3498db", lw=2, label="Posterior")
        if y_prior is not None:
            ax_pdf.plot(
                x, y_prior, color="#bdc3c7", lw=1.2, ls="--", label="Prior (uniform)"
            )
        if ci_lo is not None:
            ci_mask = (x >= ci_lo) & (x <= ci_hi)
            ax_pdf.fill_between(
                x[ci_mask],
                y_post[ci_mask],
                alpha=0.25,
                color="#3498db",
                label=f"{credible_interval:.0%} CI",
            )
            ax_pdf.axvline(ci_lo, color="#3498db", lw=0.8, ls=":")
            ax_pdf.axvline(ci_hi, color="#3498db", lw=0.8, ls=":")
        ax_pdf.axvline(
            posterior.mean,
            color="#e74c3c",
            lw=1.5,
            ls="-",
            label=f"Mean = {posterior.mean:.3f}",
        )
        ax_pdf.legend(fontsize=8)
    else:
        ax_pdf.text(
            0.5,
            0.5,
            "scipy required\nfor density curve",
            ha="center",
            va="center",
            transform=ax_pdf.transAxes,
        )
    ax_pdf.set_xlabel("Convergence Probability")
    ax_pdf.set_ylabel("Density")
    ax_pdf.set_title("Posterior Distribution")
    ax_pdf.set_xlim(0, 1)

    # Right: outcome summary bar
    ax_bar = axes[1]
    counts = [int(successes), int(failures)]
    labels = ["Converged", "Not Converged"]
    colors = ["#2ecc71", "#e74c3c"]
    bars = ax_bar.bar(labels, counts, color=colors, alpha=0.8, edgecolor="white")
    for bar, count in zip(bars, counts, strict=False):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            str(int(count)),
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax_bar.set_ylabel("Number of Cohorts")
    ax_bar.set_title(f"Observed Outcomes (n={posterior.n_observations})")
    ax_bar.set_ylim(0, max(counts) * 1.25 + 1)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def _plot_outcomes_plotly(
    x,
    y_post,
    y_prior,
    ci_lo,
    ci_hi,
    credible_interval,
    successes,
    failures,
    posterior,
    has_scipy,
    title,
):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as e:
        from py_signals.exceptions import ConfigurationError

        raise ConfigurationError("plotly is required for backend='plotly'.") from e

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "Posterior Distribution",
            f"Observed Outcomes (n={posterior.n_observations})",
        ],
    )

    if has_scipy and y_post is not None:
        fig.add_trace(
            go.Scatter(
                x=x.tolist(),
                y=y_post.tolist(),
                mode="lines",
                name="Posterior",
                line={"color": "#3498db", "width": 2},
            ),
            row=1,
            col=1,
        )
        if y_prior is not None:
            fig.add_trace(
                go.Scatter(
                    x=x.tolist(),
                    y=y_prior.tolist(),
                    mode="lines",
                    name="Prior (uniform)",
                    line={"color": "#bdc3c7", "width": 1.5, "dash": "dash"},
                ),
                row=1,
                col=1,
            )
        if ci_lo is not None:
            ci_mask = (x >= ci_lo) & (x <= ci_hi)
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([x[ci_mask], x[ci_mask][::-1]]).tolist(),
                    y=np.concatenate(
                        [y_post[ci_mask], np.zeros(ci_mask.sum())]
                    ).tolist(),
                    fill="toself",
                    fillcolor="rgba(52,152,219,0.2)",
                    line={"width": 0},
                    name=f"{credible_interval:.0%} CI",
                ),
                row=1,
                col=1,
            )
        fig.add_vline(
            x=posterior.mean,
            line={"color": "#e74c3c", "dash": "dash"},
            annotation_text=f"Mean={posterior.mean:.3f}",
            row=1,
            col=1,
        )  # type: ignore[call-arg]

    fig.add_trace(
        go.Bar(
            x=["Converged", "Not Converged"],
            y=[int(successes), int(failures)],
            marker_color=["#2ecc71", "#e74c3c"],
            name="Outcomes",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(title_text=title, height=400, width=800)
    return fig


# ---------------------------------------------------------------------------
# plot_assessment_scorecard
# ---------------------------------------------------------------------------


def plot_assessment_scorecard(
    result: AssessmentResult,
    *,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Render a compact visual scorecard for an :class:`~py_signals.assessment.signal_assessor.AssessmentResult`.

    Displays recommendation, confidence, convergence probability (with credible
    interval when a Bayesian posterior is available), expected return,
    risk/reward, and historical percentile in a structured grid layout.

    Parameters
    ----------
    result : AssessmentResult
        Assessment result from :func:`~py_signals.assessment.signal_assessor.assess_signal`.
    title : str, optional
        Plot title. Defaults to ``"Signal Scorecard: <target_period>"``.
    figsize : tuple[float, float], optional
        Figure size.
    backend : str, optional
        ``"matplotlib"`` or ``"plotly"``.

    Returns
    -------
    matplotlib.figure.Figure or plotly Figure

    Examples
    --------
    >>> result = assess_signal(panel, "2024-06")
    >>> plot_assessment_scorecard(result)
    """
    backend = check_backend(backend)
    if figsize is None:
        figsize = (9, 5)
    if title is None:
        title = f"Signal Scorecard: {result.target_period}"

    if backend == "matplotlib":
        return _scorecard_matplotlib(result, title=title, figsize=figsize)
    else:
        return _scorecard_plotly(result, title=title)


def _scorecard_matplotlib(result: AssessmentResult, *, title: str, figsize):
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import apply_style

    apply_style()

    rec_val = result.recommendation.value
    rec_color = SIGNAL_STRENGTH_COLORS.get(rec_val, "#95a5a6")

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("#f8f9fa")

    # Main recommendation panel (left)
    ax_rec = fig.add_axes([0.02, 0.15, 0.30, 0.70])
    ax_rec.set_facecolor(rec_color)
    ax_rec.set_xlim(0, 1)
    ax_rec.set_ylim(0, 1)
    ax_rec.axis("off")
    ax_rec.text(
        0.5,
        0.65,
        rec_val.replace("_", " ").upper(),
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="white",
        wrap=True,
    )
    ax_rec.text(
        0.5,
        0.40,
        f"M+{result.horizon}",
        ha="center",
        va="center",
        fontsize=11,
        color="white",
        alpha=0.9,
    )
    ax_rec.text(
        0.5,
        0.20,
        f"Confidence: {result.confidence.value.upper()}",
        ha="center",
        va="center",
        fontsize=9,
        color="white",
        alpha=0.85,
    )

    # Metrics grid (right)
    ax_metrics = fig.add_axes([0.35, 0.10, 0.62, 0.80])
    ax_metrics.axis("off")
    ax_metrics.set_xlim(0, 1)
    ax_metrics.set_ylim(0, 1)

    ci = result.convergence_credible_interval
    if ci is not None:
        conv_str = f"{result.convergence_probability:.1%}  [{ci[0]:.1%}–{ci[1]:.1%}]"
    else:
        conv_str = f"{result.convergence_probability:.1%}"

    metrics = [
        ("Target Period", result.target_period),
        ("Observation Date", str(result.observation_date.date())),
        ("Current Divergence", f"{result.current_divergence:.3f}"),
        ("Historical Percentile", f"{result.historical_context.percentile:.1f}%"),
        ("Z-Score", f"{result.historical_context.z_score:.2f}"),
        ("Convergence Probability", conv_str),
        ("Expected Return", f"{result.expected_return:.2%}"),
        ("Risk / Reward", f"{result.risk_reward_ratio:.2f}×"),
    ]

    row_h = 0.10
    y_start = 0.90
    for i, (label, value) in enumerate(metrics):
        y = y_start - i * row_h
        bg_color = "#ffffff" if i % 2 == 0 else "#f0f3f7"
        bg = mpatches.FancyBboxPatch(
            (0, y - 0.065),
            1,
            row_h * 0.9,
            boxstyle="round,pad=0.01",
            facecolor=bg_color,
            edgecolor="none",
            transform=ax_metrics.transData,
        )
        ax_metrics.add_patch(bg)
        ax_metrics.text(
            0.02,
            y - 0.02,
            label + ":",
            fontsize=8.5,
            color="#555",
            ha="left",
            va="center",
        )
        ax_metrics.text(
            0.98,
            y - 0.02,
            value,
            fontsize=8.5,
            color="#1a1a2e",
            ha="right",
            va="center",
            fontweight="bold",
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97)
    return fig


def _scorecard_plotly(result: AssessmentResult, *, title: str):
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        from py_signals.exceptions import ConfigurationError

        raise ConfigurationError("plotly is required for backend='plotly'.") from e

    rec_val = result.recommendation.value
    rec_color = SIGNAL_STRENGTH_COLORS.get(rec_val, "#95a5a6")
    ci = result.convergence_credible_interval
    conv_str = (
        f"{result.convergence_probability:.1%} [{ci[0]:.1%}–{ci[1]:.1%}]"
        if ci is not None
        else f"{result.convergence_probability:.1%}"
    )

    labels = [
        "Recommendation",
        "Horizon",
        "Confidence",
        "Target Period",
        "Observation Date",
        "Current Divergence",
        "Historical Percentile",
        "Z-Score",
        "Convergence Probability",
        "Expected Return",
        "Risk/Reward",
    ]
    values = [
        rec_val.replace("_", " ").upper(),
        f"M+{result.horizon}",
        result.confidence.value.upper(),
        result.target_period,
        str(result.observation_date.date()),
        f"{result.current_divergence:.3f}",
        f"{result.historical_context.percentile:.1f}%",
        f"{result.historical_context.z_score:.2f}",
        conv_str,
        f"{result.expected_return:.2%}",
        f"{result.risk_reward_ratio:.2f}×",
    ]

    fill_colors = [rec_color] * 3 + ["white"] * (len(labels) - 3)
    font_colors = ["white"] * 3 + ["#1a1a2e"] * (len(labels) - 3)

    fig = go.Figure(
        data=[
            go.Table(
                header={
                    "values": ["Metric", "Value"],
                    "fill_color": "#1a1a2e",
                    "font": {"color": "white", "size": 12},
                    "align": "left",
                },
                cells={
                    "values": [labels, values],
                    "fill_color": [fill_colors, fill_colors],
                    "font": {"color": [font_colors, font_colors], "size": 11},
                    "align": ["left", "right"],
                    "height": 28,
                },
            )
        ]
    )
    fig.update_layout(title_text=title, height=420, width=600)
    return fig


# ---------------------------------------------------------------------------
# plot_signal_evolution
# ---------------------------------------------------------------------------


def plot_signal_evolution(
    evolution_df: pd.DataFrame,
    *,
    target_period: str | None = None,
    show_confidence: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Visualise how the signal assessment evolved over time for a target period.

    Takes the DataFrame returned by
    :func:`~py_signals.assessment.signal_assessor.assess_signal_evolution`
    and plots:

    * **Top panel**: convergence probability over time with shaded confidence bands
    * **Bottom panel**: recommendation category as a colour-coded step line

    Parameters
    ----------
    evolution_df : pd.DataFrame
        Output of ``assess_signal_evolution()`` with columns
        ``observation_date``, ``recommendation``, ``direction``,
        ``confidence``, ``current_divergence``, ``convergence_probability``,
        ``strength``.
    target_period : str, optional
        Used in the default title if provided.
    show_confidence : bool, default True
        Shade the confidence level as background bands on the probability plot.
    title : str, optional
        Plot title.
    figsize : tuple[float, float], optional
        Figure size.
    backend : str, optional
        ``"matplotlib"`` or ``"plotly"``.

    Returns
    -------
    matplotlib.figure.Figure or plotly Figure

    Examples
    --------
    >>> evolution = assess_signal_evolution(panel, "2024-06")
    >>> plot_signal_evolution(evolution, target_period="2024-06")
    """
    backend = check_backend(backend)
    if figsize is None:
        figsize = (11, 6)
    label = target_period or "Target Period"
    if title is None:
        title = f"Signal Evolution: {label}"

    df = evolution_df.copy()
    df["observation_date"] = pd.to_datetime(df["observation_date"])
    df = df.sort_values("observation_date").reset_index(drop=True)

    if backend == "matplotlib":
        return _evolution_matplotlib(
            df, title=title, figsize=figsize, show_confidence=show_confidence
        )
    else:
        return _evolution_plotly(df, title=title, show_confidence=show_confidence)


# Recommendation → numeric position (for step plot)
_REC_ORDER = {
    "strong_long": 3,
    "long": 2,
    "weak_long": 1,
    "hold": 0,
    "weak_short": -1,
    "short": -2,
    "strong_short": -3,
    "wait": -4,
    "no_trade": -4,
}
_CONF_ALPHA = {"high": 0.20, "moderate": 0.12, "low": 0.06, "insufficient_data": 0.03}


def _evolution_matplotlib(df, *, title, figsize, show_confidence):
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import apply_style

    apply_style()

    fig, (ax_prob, ax_rec) = plt.subplots(
        2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    dates = df["observation_date"].values
    probs = df["convergence_probability"].values

    # --- Probability panel ---
    ax_prob.plot(
        dates, probs, color="#3498db", lw=2, marker="o", ms=3, label="Conv. probability"
    )
    ax_prob.axhline(0.5, color="#95a5a6", lw=0.8, ls="--", alpha=0.7)
    ax_prob.set_ylabel("Convergence Probability")
    ax_prob.set_ylim(-0.02, 1.02)

    if show_confidence and "confidence" in df.columns:
        conf_colors = {
            "high": "#2ecc71",
            "moderate": "#f39c12",
            "low": "#e74c3c",
            "insufficient_data": "#bdc3c7",
        }
        for _, row in df.iterrows():
            alpha = _CONF_ALPHA.get(row["confidence"], 0.05)
            color = conf_colors.get(row["confidence"], "#bdc3c7")
            ax_prob.axvspan(
                row["observation_date"],
                row["observation_date"],
                alpha=alpha,
                color=color,
                lw=0,
            )

    # --- Recommendation step panel ---
    rec_numeric = df["recommendation"].map(_REC_ORDER).fillna(0)
    rec_colors = [
        SIGNAL_STRENGTH_COLORS.get(r, "#95a5a6") for r in df["recommendation"]
    ]
    for i in range(len(df) - 1):
        ax_rec.fill_between(
            [dates[i], dates[i + 1]],
            [0, 0],
            [rec_numeric.iloc[i], rec_numeric.iloc[i]],
            color=rec_colors[i],
            alpha=0.6,
            step="post",
        )
    ax_rec.step(dates, rec_numeric, color="#1a1a2e", lw=1.2, where="post")
    ax_rec.set_yticks(list(range(-4, 4)))
    ax_rec.set_yticklabels(
        [
            "No Trade / Wait",
            "Strong Short",
            "Short",
            "Weak Short",
            "Hold",
            "Weak Long",
            "Long",
            "Strong Long",
        ],
        fontsize=7,
    )
    ax_rec.set_ylabel("Recommendation")
    ax_rec.set_xlabel("Observation Date")

    # Current divergence as secondary axis
    ax2 = ax_prob.twinx()
    ax2.plot(
        dates,
        df["current_divergence"].values,
        color="#e74c3c",
        lw=1,
        ls="--",
        alpha=0.5,
        label="Divergence",
    )
    ax2.set_ylabel("Divergence", color="#e74c3c", fontsize=8)
    ax2.tick_params(axis="y", labelcolor="#e74c3c", labelsize=7)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def _evolution_plotly(df, *, title, show_confidence):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as e:
        from py_signals.exceptions import ConfigurationError

        raise ConfigurationError("plotly is required for backend='plotly'.") from e

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        subplot_titles=["Convergence Probability", "Recommendation"],
    )

    dates = df["observation_date"].tolist()

    # Probability line
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["convergence_probability"].tolist(),
            mode="lines+markers",
            name="Conv. probability",
            line={"color": "#3498db", "width": 2},
        ),
        row=1,
        col=1,
    )

    # Divergence secondary
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["current_divergence"].tolist(),
            mode="lines",
            name="Divergence",
            line={"color": "#e74c3c", "width": 1.5, "dash": "dot"},
            yaxis="y3",
        ),
        row=1,
        col=1,
    )

    # Recommendation numeric
    rec_numeric = df["recommendation"].map(_REC_ORDER).fillna(0).tolist()
    rec_colors = [
        SIGNAL_STRENGTH_COLORS.get(r, "#95a5a6") for r in df["recommendation"]
    ]
    fig.add_trace(
        go.Bar(
            x=dates,
            y=rec_numeric,
            marker_color=rec_colors,
            name="Recommendation",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(title_text=title, height=550, width=900)
    return fig


# ---------------------------------------------------------------------------
# plot_calibration_curve
# ---------------------------------------------------------------------------


def plot_calibration_curve(
    report: CalibrationReport,
    *,
    show_counts: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    backend: str | None = None,
) -> PlotFigure:
    """
    Plot a reliability (calibration) curve from a :class:`CalibrationReport`.

    Renders the diagonal perfect-calibration reference, the reliability curve
    (empirical frequency versus mean predicted probability per bin), and—when
    ``show_counts`` is set—a companion bar panel of per-bin observation counts.
    The Brier score and expected calibration error are annotated in the title.

    Parameters
    ----------
    report : CalibrationReport
        Result of
        :func:`~py_signals.analysis.bayesian.calibration_report`.
    show_counts : bool, default True
        Add a second panel with the per-bin observation counts.
    title : str, optional
        Plot title. Defaults to a title carrying the Brier score and ECE.
    figsize : tuple[float, float], optional
        Figure size.
    backend : str, optional
        ``"matplotlib"`` or ``"plotly"``. Defaults to the configured backend.

    Returns
    -------
    matplotlib.figure.Figure or plotly Figure

    Raises
    ------
    ImportError
        If the requested backend library is not installed.

    Examples
    --------
    >>> from py_signals.analysis.bayesian import calibration_report
    >>> report = calibration_report(predicted, outcomes, n_bins=10)
    >>> plot_calibration_curve(report)
    """
    backend = check_backend(backend)
    if figsize is None:
        figsize = (10, 5) if show_counts else (6, 6)
    if title is None:
        title = (
            "Calibration Curve "
            f"(Brier={report.brier_score:.3f}, "
            f"ECE={report.expected_calibration_error:.3f})"
        )

    # Bin centres for the count bars (uniform: midpoints; quantile: still midpoints).
    bin_centres = (report.bin_edges[:-1] + report.bin_edges[1:]) / 2.0
    # Filled bins only for the reliability curve.
    filled = report.bin_counts > 0
    mean_pred = report.mean_predicted[filled]
    emp_freq = report.empirical_frequency[filled]

    if backend == "matplotlib":
        return _calibration_matplotlib(
            mean_pred=mean_pred,
            emp_freq=emp_freq,
            bin_centres=bin_centres,
            bin_counts=report.bin_counts,
            bin_edges=report.bin_edges,
            show_counts=show_counts,
            title=title,
            figsize=figsize,
        )
    else:
        return _calibration_plotly(
            mean_pred=mean_pred,
            emp_freq=emp_freq,
            bin_centres=bin_centres,
            bin_counts=report.bin_counts,
            bin_edges=report.bin_edges,
            show_counts=show_counts,
            title=title,
        )


def _calibration_matplotlib(
    *,
    mean_pred,
    emp_freq,
    bin_centres,
    bin_counts,
    bin_edges,
    show_counts,
    title,
    figsize,
):
    import matplotlib.pyplot as plt

    from py_signals.visualization.config import apply_style

    apply_style()

    if show_counts:
        fig, (ax_rel, ax_cnt) = plt.subplots(
            1, 2, figsize=figsize, gridspec_kw={"width_ratios": [3, 2]}
        )
    else:
        fig, ax_rel = plt.subplots(1, 1, figsize=figsize)
        ax_cnt = None

    # Reliability panel.
    ax_rel.plot(
        [0, 1], [0, 1], color="#95a5a6", lw=1.2, ls="--", label="Perfect calibration"
    )
    ax_rel.plot(
        mean_pred,
        emp_freq,
        color="#3498db",
        lw=2,
        marker="o",
        ms=6,
        label="Reliability curve",
    )
    ax_rel.set_xlabel("Mean predicted probability")
    ax_rel.set_ylabel("Empirical frequency")
    ax_rel.set_title("Reliability")
    ax_rel.set_xlim(0, 1)
    ax_rel.set_ylim(0, 1)
    ax_rel.set_aspect("equal", adjustable="box")
    ax_rel.legend(fontsize=8, loc="upper left")

    # Count panel.
    if show_counts and ax_cnt is not None:
        widths = np.diff(bin_edges)
        ax_cnt.bar(
            bin_centres,
            bin_counts,
            width=widths * 0.9,
            color="#3498db",
            alpha=0.7,
            edgecolor="white",
        )
        ax_cnt.set_xlabel("Predicted probability")
        ax_cnt.set_ylabel("Count")
        ax_cnt.set_title("Bin counts")
        ax_cnt.set_xlim(0, 1)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def _calibration_plotly(
    *,
    mean_pred,
    emp_freq,
    bin_centres,
    bin_counts,
    bin_edges,
    show_counts,
    title,
):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as e:
        from py_signals.exceptions import ConfigurationError

        raise ConfigurationError("plotly is required for backend='plotly'.") from e

    if show_counts:
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.6, 0.4],
            subplot_titles=["Reliability", "Bin counts"],
        )
    else:
        fig = make_subplots(rows=1, cols=1, subplot_titles=["Reliability"])

    # Diagonal reference.
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": "#95a5a6", "width": 1.5, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    # Reliability curve.
    fig.add_trace(
        go.Scatter(
            x=mean_pred.tolist(),
            y=emp_freq.tolist(),
            mode="lines+markers",
            name="Reliability curve",
            line={"color": "#3498db", "width": 2},
            marker={"size": 8},
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(
        title_text="Mean predicted probability", range=[0, 1], row=1, col=1
    )
    fig.update_yaxes(title_text="Empirical frequency", range=[0, 1], row=1, col=1)

    if show_counts:
        widths = np.diff(bin_edges)
        fig.add_trace(
            go.Bar(
                x=bin_centres.tolist(),
                y=bin_counts.tolist(),
                width=(widths * 0.9).tolist(),
                marker_color="#3498db",
                opacity=0.7,
                name="Bin counts",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(title_text="Predicted probability", range=[0, 1], row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)

    fig.update_layout(title_text=title, height=450, width=900 if show_counts else 550)
    return fig
