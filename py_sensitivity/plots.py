"""
Plotly visualization helpers for SensitivityResult.

One function per plot type, each returning a ``plotly.graph_objects.Figure``.
All helpers accept either a :class:`SensitivityResult` or a flat DataFrame
(the ``scores`` or ``curves`` frame). When given a SensitivityResult, they
pick the right frame automatically.

The package-level convenience is ``SensitivityResult.plot()`` which dispatches
by ``plot_type``.
"""

from typing import Any, Optional, Union

import pandas as pd

from py_sensitivity.result import SensitivityResult
from py_visualize.themes import apply_theme


def _scores(result: Union[SensitivityResult, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(result, SensitivityResult):
        return result.scores
    return result


def _curves(result: Union[SensitivityResult, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(result, SensitivityResult):
        if result.curves is None:
            raise ValueError(
                f"SensitivityResult(method={result.method!r}) has no curves. "
                f"This plot type requires a curve-producing method "
                f"(pdp, ice, ale, oat, tornado)."
            )
        return result.curves
    return result


def _require_plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - plotly is a core dep
        raise ImportError(
            "Plotly is required for py_sensitivity plots. "
            "Install via `pip install plotly>=5.0.0`."
        ) from exc
    return go


# ---------------------------------------------------------------------- #
# Importance bar                                                         #
# ---------------------------------------------------------------------- #


def importance_bar(
    result: Union[SensitivityResult, pd.DataFrame],
    *,
    top_n: Optional[int] = 15,
    title: Optional[str] = None,
    color_by_category: bool = True,
    height: int = 400,
) -> Any:
    """
    Horizontal bar chart of per-feature importance, sorted by rank.

    Works with any method that populates ``scores['importance']``
    (PFI, PDP, ALE, tornado, elasticity, Morris).
    """
    go = _require_plotly()
    scores = _scores(result)
    if scores.empty:
        return go.Figure()

    plot_scores = scores[scores["group"].isna() | (scores["group"] != "__aggregate__")]
    plot_scores = plot_scores[
        plot_scores["model_id"].isna() | (plot_scores["model_id"] != "__aggregate__")
    ]

    label_col = _comparison_column(plot_scores)
    if label_col is not None:
        return _importance_bar_grouped(
            go, result, plot_scores, label_col, top_n=top_n, title=title, height=height
        )

    plot_scores = plot_scores.sort_values("rank")
    if top_n is not None:
        plot_scores = plot_scores.head(top_n)

    if color_by_category and "importance_category" in plot_scores.columns:
        color_map = {"critical": "#e74c3c", "moderate": "#f39c12", "minor": "#95a5a6"}
        colors = [color_map.get(cat, "#3498db") for cat in plot_scores["importance_category"]]
    else:
        colors = "#3498db"

    fig = go.Figure(
        data=go.Bar(
            x=plot_scores["importance"],
            y=plot_scores["feature"],
            orientation="h",
            marker_color=colors,
            error_x=(
                dict(
                    type="data",
                    array=plot_scores["importance_std"].fillna(0),
                    visible=True,
                    color="#444",
                    thickness=1,
                )
                if plot_scores["importance_std"].notna().any()
                else None
            ),
            hovertemplate="<b>%{y}</b><br>importance: %{x:.4f}<extra></extra>",
        )
    )

    method_label = result.method if isinstance(result, SensitivityResult) else "sensitivity"
    fig.update_layout(
        title=title or f"Feature importance ({method_label})",
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis=dict(autorange="reversed"),  # top rank at top
        height=height,
        plot_bgcolor="white",
    )
    return fig


def _comparison_column(scores: pd.DataFrame) -> Optional[str]:
    """``'model_id'`` or ``'group'`` when the scores hold more than one fit."""
    for col in ("model_id", "group"):
        if col in scores.columns:
            values = scores[col].dropna().unique()
            if len(values) > 1:
                return col
    return None


def _importance_bar_grouped(
    go: Any,
    result: Any,
    scores: pd.DataFrame,
    label_col: str,
    *,
    top_n: Optional[int],
    title: Optional[str],
    height: int,
) -> Any:
    """One bar trace per fit, features ordered by their mean importance."""
    scores = scores[scores[label_col].notna()]
    order = (
        scores.groupby("feature")["importance"].mean().sort_values(ascending=False).index.tolist()
    )
    if top_n is not None:
        order = order[:top_n]
    fig = go.Figure()
    for label, frame in scores.groupby(label_col, sort=False):
        frame = frame[frame["feature"].isin(order)]
        frame = frame.set_index("feature")
        frame = frame.loc[[f for f in order if f in frame.index]]
        std = frame["importance_std"]
        fig.add_trace(
            go.Bar(
                name=str(label),
                x=frame["importance"],
                y=frame.index,
                orientation="h",
                error_x=(
                    dict(type="data", array=std.fillna(0), visible=True, thickness=1)
                    if std.notna().any()
                    else None
                ),
                hovertemplate="<b>%{y}</b><br>importance: %{x:.4f}<extra>"
                + str(label)
                + "</extra>",
            )
        )
    method_label = result.method if isinstance(result, SensitivityResult) else "sensitivity"
    fig.update_layout(
        title=title or f"Feature importance by model ({method_label})",
        xaxis_title="Importance",
        yaxis_title="Feature",
        yaxis=dict(autorange="reversed", categoryorder="array", categoryarray=order),
        barmode="group",
        height=max(height, 28 * len(order) * len(fig.data)),
        plot_bgcolor="white",
    )
    return fig


# ---------------------------------------------------------------------- #
# PDP / ICE / ALE line                                                   #
# ---------------------------------------------------------------------- #


def _top_ranked_feature(
    result: Union[SensitivityResult, pd.DataFrame], curves: pd.DataFrame
) -> str:
    """
    The top-ranked feature that has a curve.

    Uses the ``rank`` of the scores (the best rank over models for a
    comparison, ignoring ``'__aggregate__'`` rows). A bare curves frame has
    no rank, so the feature with the largest absolute effect wins.
    """
    present = list(curves["feature"].unique())
    scores = result.scores if isinstance(result, SensitivityResult) else None
    if scores is not None and "rank" in scores.columns and not scores.empty:
        keep = scores[scores["feature"].isin(present)]
        for col in ("model_id", "group"):
            if col in keep.columns:
                keep = keep[keep[col].isna() | (keep[col] != "__aggregate__")]
        keep = keep[keep["rank"].notna()]
        if not keep.empty:
            return keep.sort_values("rank").iloc[0]["feature"]
    strength = curves.assign(_abs=curves["effect"].abs()).groupby("feature")["_abs"].max()
    return strength.idxmax()


def curve_line(
    result: Union[SensitivityResult, pd.DataFrame],
    *,
    feature: Optional[str] = None,
    title: Optional[str] = None,
    height: int = 400,
    max_ice_curves: int = 50,
) -> Any:
    """
    Line plot of a sensitivity curve (PDP, ICE, ALE, OAT sweep).

    ``feature=None`` plots the top-ranked feature.

    If the curves frame contains multiple observation_id values (ICE), each
    is drawn as a translucent line. For PDP/ALE (observation_id=-1) a
    single bold line is drawn.
    """
    go = _require_plotly()
    curves = _curves(result)

    if feature is None:
        features = curves["feature"].unique()
        if len(features) == 0:
            return go.Figure()
        feature = _top_ranked_feature(result, curves)

    feature_curves = curves[curves["feature"] == feature]
    if feature_curves.empty:
        return go.Figure()

    fig = go.Figure()

    # ICE: multiple observation IDs
    obs_ids = feature_curves["observation_id"].unique()
    if len(obs_ids) > 1 and all(oid >= 0 for oid in obs_ids):
        sample_obs = obs_ids[:max_ice_curves]
        for obs_id in sample_obs:
            sub = feature_curves[feature_curves["observation_id"] == obs_id]
            fig.add_trace(
                go.Scatter(
                    x=sub["feature_value"],
                    y=sub["effect"],
                    mode="lines",
                    line=dict(color="#3498db", width=1),
                    opacity=0.35,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        # Average curve in bold
        avg = feature_curves.groupby("feature_value")["effect"].mean().reset_index()
        fig.add_trace(
            go.Scatter(
                x=avg["feature_value"],
                y=avg["effect"],
                mode="lines",
                name="Average",
                line=dict(color="#2c3e50", width=3),
            )
        )
    else:
        # PDP / ALE / OAT: single curve
        fig.add_trace(
            go.Scatter(
                x=feature_curves["feature_value"],
                y=feature_curves["effect"],
                mode="lines+markers",
                line=dict(color="#3498db", width=3),
                marker=dict(size=6),
                name=feature,
            )
        )

    method_label = result.method if isinstance(result, SensitivityResult) else "sensitivity"
    fig.update_layout(
        title=title or f"{method_label.upper()} curve: {feature}",
        xaxis_title=feature,
        yaxis_title="Effect (centered)",
        height=height,
        plot_bgcolor="white",
        hovermode="x unified",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    return fig


# ---------------------------------------------------------------------- #
# 2-D heatmap                                                            #
# ---------------------------------------------------------------------- #


def heatmap_2d(
    result: Union[SensitivityResult, pd.DataFrame],
    *,
    feature: Optional[str] = None,
    title: Optional[str] = None,
    height: int = 450,
) -> Any:
    """
    Heatmap of a ``pdp_2d`` or ``ale_2d`` surface.

    ``feature`` is a pair label such as ``'temp:stocks'``; ``None`` plots the
    top-ranked pair. Cells with no observation (``ale_2d``) are left blank.
    """
    go = _require_plotly()
    curves = _curves(result)
    if "feature_value_2" not in curves.columns or curves["feature_value_2"].isna().all():
        raise ValueError(
            "heatmap needs a 2-D curves frame with feature_value_2 "
            "(use method='pdp_2d' or 'ale_2d')."
        )
    if feature is None:
        feature = _top_ranked_feature(result, curves)
    sub = curves[curves["feature"] == feature]
    if sub.empty:
        return go.Figure()

    first = sub["feature_1"].iloc[0] if "feature_1" in sub.columns else feature.split(":")[0]
    second = sub["feature_2"].iloc[0] if "feature_2" in sub.columns else feature.split(":")[-1]
    grid = (
        sub.pivot_table(
            index="feature_value_2",
            columns="feature_value",
            values="effect",
            aggfunc="mean",
            dropna=False,
        )
        .sort_index()
        .sort_index(axis=1)
    )

    method_label = result.method if isinstance(result, SensitivityResult) else "sensitivity"
    fig = go.Figure(
        data=go.Heatmap(
            x=grid.columns.to_numpy(),
            y=grid.index.to_numpy(),
            z=grid.to_numpy(),
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Effect"),
            hovertemplate=f"{first}: %{{x:.3g}}<br>{second}: %{{y:.3g}}<br>effect: %{{z:.4f}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title or f"{method_label.upper()} surface: {feature}",
        xaxis_title=first,
        yaxis_title=second,
        height=height,
        plot_bgcolor="white",
    )
    return fig


# ---------------------------------------------------------------------- #
# Tornado                                                                #
# ---------------------------------------------------------------------- #


def tornado_chart(
    result: Union[SensitivityResult, pd.DataFrame],
    *,
    title: Optional[str] = None,
    height: int = 400,
) -> Any:
    """
    Stakeholder-facing tornado chart for a ``method='tornado'`` result.

    Expects a curves frame with two ``feature_value`` entries per feature
    (low and high shocks). Each feature becomes a horizontal bar split at
    the baseline forecast, sorted by ``|high - low|``.
    """
    go = _require_plotly()
    curves = _curves(result)

    # Compute per-feature low/high effects
    pivot = curves.pivot_table(
        index="feature",
        columns="feature_value",
        values="effect",
        aggfunc="mean",
    ).reset_index()

    if pivot.shape[1] < 3:
        raise ValueError(
            "tornado_chart requires a curves frame with at least two "
            "feature_value entries per feature (use method='tornado')."
        )

    shock_cols = [c for c in pivot.columns if c != "feature"]
    low_shock = min(shock_cols)
    high_shock = max(shock_cols)
    shock_type = (
        result.metadata.get("shock_type", "proportional")
        if isinstance(result, SensitivityResult)
        else "proportional"
    )
    if shock_type == "additive":
        fmt = lambda v: f"Shock {v:+g} units"  # noqa: E731
    elif shock_type == "sd":
        fmt = lambda v: f"Shock {v:+g} sd"  # noqa: E731
    else:
        fmt = lambda v: f"Shock {v:+.0%}"  # noqa: E731

    pivot["gap"] = (pivot[high_shock] - pivot[low_shock]).abs()
    pivot = pivot.sort_values("gap", ascending=True).reset_index(drop=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=fmt(low_shock),
            y=pivot["feature"],
            x=pivot[low_shock],
            orientation="h",
            marker_color="#e74c3c",
            hovertemplate="<b>%{y}</b><br>low: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name=fmt(high_shock),
            y=pivot["feature"],
            x=pivot[high_shock],
            orientation="h",
            marker_color="#2ecc71",
            hovertemplate="<b>%{y}</b><br>high: %{x:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title or "Tornado chart",
        xaxis_title="Effect on forecast",
        yaxis_title="Feature",
        barmode="overlay",
        height=height,
        plot_bgcolor="white",
    )
    fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    return fig


# ---------------------------------------------------------------------- #
# Morris mu_star vs sigma scatter                                        #
# ---------------------------------------------------------------------- #


def morris_ee_scatter(
    result: Union[SensitivityResult, pd.DataFrame],
    *,
    title: Optional[str] = None,
    height: int = 500,
) -> Any:
    """
    Morris elementary effects scatter: ``mu_star`` vs ``sigma`` per feature.

    Points far from the origin are important (high mu_star). Points far
    from the diagonal are nonlinear or interacting (high sigma).
    """
    go = _require_plotly()
    scores = _scores(result)

    if "mu_star" not in scores.columns or "sigma" not in scores.columns:
        raise ValueError(
            "morris_ee_scatter requires a Morris result with mu_star and "
            "sigma columns (use method='morris')."
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=scores["mu_star"],
            y=scores["sigma"],
            mode="markers+text",
            text=scores["feature"],
            textposition="top right",
            marker=dict(size=12, color="#3498db"),
            hovertemplate=(
                "<b>%{text}</b><br>" "mu_star: %{x:.4f}<br>" "sigma: %{y:.4f}<extra></extra>"
            ),
        )
    )

    # Reference line sigma = mu_star
    max_val = max(scores["mu_star"].max(), scores["sigma"].max())
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            line=dict(color="gray", dash="dash"),
            name="sigma = mu*",
            showlegend=True,
        )
    )

    fig.update_layout(
        title=title or "Morris elementary effects",
        xaxis_title="mu* (importance)",
        yaxis_title="sigma (nonlinearity / interaction)",
        height=height,
        plot_bgcolor="white",
        hovermode="closest",
    )
    return fig


# ---------------------------------------------------------------------- #
# Importance stability                                                   #
# ---------------------------------------------------------------------- #


def plot_importance_stability(
    result: Any,
    *,
    title: Optional[str] = None,
    height: int = 420,
) -> Any:
    """Box plot of per-split importance, one box per variable.

    ``result`` is an :class:`~py_sensitivity.stability.ImportanceStability`
    (or any object with a ``detail`` frame of ``variable`` and ``importance``).
    """
    go = _require_plotly()
    detail = result.detail if hasattr(result, "detail") else result
    if not isinstance(detail, pd.DataFrame) or detail.empty:
        return apply_theme(go.Figure())

    fig = go.Figure()
    for variable, frame in detail.groupby("variable", sort=False):
        fig.add_trace(
            go.Box(
                x=[str(variable)] * len(frame),
                y=frame["importance"],
                name=str(variable),
                boxpoints="all",
            )
        )
    fig.update_layout(
        title=title or "Importance stability across resamples",
        xaxis_title="variable",
        yaxis_title="importance",
        height=height,
        showlegend=False,
    )
    return apply_theme(fig)


# ---------------------------------------------------------------------- #
# Dispatch                                                               #
# ---------------------------------------------------------------------- #


def plot_sensitivity(
    result: SensitivityResult,
    plot_type: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """
    Convenience dispatcher: pick a plot type based on the result's method.

    Default plot_types by method:
      - pfi, morris, elasticity: importance_bar
      - pdp, ice, ale, oat: curve_line
      - tornado: tornado_chart
      - pdp_2d, ale_2d: heatmap
    """
    if plot_type is None:
        mapping = {
            "pfi": "importance_bar",
            "morris": "morris_ee_scatter",
            "elasticity": "importance_bar",
            "pdp": "curve_line",
            "ice": "curve_line",
            "ale": "curve_line",
            "oat": "curve_line",
            "tornado": "tornado_chart",
            "pdp_2d": "heatmap",
            "ale_2d": "heatmap",
        }
        plot_type = mapping.get(result.method, "importance_bar")

    if plot_type == "importance_bar":
        return importance_bar(result, **kwargs)
    if plot_type == "curve_line":
        return curve_line(result, **kwargs)
    if plot_type == "heatmap":
        return heatmap_2d(result, **kwargs)
    if plot_type == "tornado_chart":
        return tornado_chart(result, **kwargs)
    if plot_type == "morris_ee_scatter":
        return morris_ee_scatter(result, **kwargs)

    raise ValueError(
        f"Unknown plot_type={plot_type!r}. Use 'importance_bar', 'curve_line', "
        f"'heatmap', 'tornado_chart', or 'morris_ee_scatter'."
    )
