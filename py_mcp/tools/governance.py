"""MCP tools for vintage backtests, Diebold-Mariano, MLflow, StorySet, grouped plots."""

import logging
import math
from typing import Optional

from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec
from py_yardstick.forecast_eval import dm_test

logger = logging.getLogger("py_mcp.tools.governance")


@mcp.tool()
@handle_tool_error
def run_vintage_backtest(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str,
    date_col: str,
    as_of_col: str,
    initial: str = "365 days",
    assess: str = "90 days",
    group_by: Optional[str] = None,
    model_params: Optional[dict] = None,
) -> str:
    """Run a vintage backtest (``VintageCV``), not rolling-origin.

    Distinct from ``run_backtest``, which is rolling-origin ``fit_resamples``.
    Predictors use ``future_predictors="first_release"`` so fold RMSE stays
    numeric after the library default flipped to ``"unavailable"``.
    ``model_params`` may include ``mode`` and ``quantile_levels``. Those keys
    are applied with ``set_mode`` and are not factory arguments.
    """
    from py_backtest import VintageCV
    from py_mcp.tools.modeling import _import_model_func
    from py_workflows.workflow import Workflow

    data = ctx.lifespan_context.datasets.get(dataset_id)
    for col in (date_col, as_of_col):
        if col not in data.columns:
            raise MCPToolError(
                f"Column '{col}' not found",
                f"Available: {list(data.columns)}",
            )
    try:
        spec = build_model_spec(
            _import_model_func(model_type),
            engine,
            model_params,
            default_unknown=False,
        )
    except Exception as exc:
        raise MCPToolError("Failed to build model spec", str(exc)) from exc

    cv = VintageCV(
        data=data,
        as_of_col=as_of_col,
        date_column=date_col,
        initial=initial,
        assess=assess,
        group_col=group_by,
        # Library default is now "unavailable" (strict PIT). This tool reports
        # numeric fold RMSE, which needs the previous first-release fill.
        future_predictors="first_release",
    )
    wf = Workflow().add_formula(formula).add_model(spec)
    rows = []
    for i, split in enumerate(cv):
        train, test = split.training(), split.testing()
        if len(train) == 0 or len(test) == 0:
            continue
        fit = wf.fit(train)
        pred = fit.predict(test)
        outcome = formula.split("~")[0].strip()
        y = test[outcome].reset_index(drop=True)
        yhat = pred[".pred"].reset_index(drop=True)
        n = min(len(y), len(yhat))
        err = (y.iloc[:n] - yhat.iloc[:n]).astype(float)
        rows.append({"fold": i, "n_test": n, "rmse": float((err**2).mean() ** 0.5)})
    if not rows:
        raise MCPToolError("VintageCV produced no evaluable folds", "Check initial/assess/group_by")
    import pandas as pd

    return dataframe_to_markdown(pd.DataFrame(rows), title="Vintage backtest folds")


@mcp.tool()
@handle_tool_error
def compare_models_diebold_mariano(
    ctx: Context,
    model_id_a: str,
    model_id_b: str,
    metric: str = "rmse",
    alpha: float = 0.05,
    h: int = 1,
) -> str:
    """Diebold-Mariano test on two fitted models' extract_outputs residuals.

    The statistic is ``py_yardstick.forecast_eval.dm_test`` (Newey-West variance
    and the Harvey-Leybourne-Newbold correction). ``rmse`` and ``mse`` use
    squared loss. ``mae`` uses absolute loss. ``h`` is the forecast horizon
    and defaults to 1. The largest accepted horizon is 24, so the
    Newey-West loop stays small. Residuals are paired in row order, so the
    two models need the same number of rows.
    """
    loss_for = {"rmse": "squared", "mse": "squared", "mae": "absolute"}
    if metric not in loss_for:
        raise MCPToolError(f"Unknown metric '{metric}'", "Use rmse, mse, or mae")
    if isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= 24:
        raise MCPToolError("h must be an integer from 1 to 24", "Use h=1 for one-step errors")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise MCPToolError("alpha must be between 0 and 1", "Try 0.05")

    fit_a = ctx.lifespan_context.models.get(model_id_a)
    fit_b = ctx.lifespan_context.models.get(model_id_b)
    out_a, _, _ = fit_a.extract_outputs()
    out_b, _, _ = fit_b.extract_outputs()
    if "residuals" not in out_a.columns or "residuals" not in out_b.columns:
        raise MCPToolError("Both models must expose residuals in extract_outputs()")
    if len(out_a) != len(out_b):
        raise MCPToolError(
            "The two models do not have the same number of residual rows",
            f"{model_id_a} has {len(out_a)} rows and {model_id_b} has {len(out_b)}",
            "Compare models fitted and scored on the same rows",
        )
    e1 = out_a["residuals"].astype(float).to_numpy()
    e2 = out_b["residuals"].astype(float).to_numpy()
    try:
        table = dm_test(e1, e2, h=h, loss=loss_for[metric], hln=True)
    except ValueError as exc:
        raise MCPToolError("Diebold-Mariano could not be computed", str(exc)) from exc
    values = dict(zip(table["metric"], table["value"]))
    stat = float(values["dm_statistic"])
    p = float(values["p_value"])
    n_used = int(values["n"])
    mean_d = float(values["mean_loss_diff"])
    if n_used < 8 or not math.isfinite(p):
        raise MCPToolError("Not enough paired residuals for Diebold-Mariano")
    winner = model_id_a if mean_d < 0 else model_id_b
    sig = "significant" if p < alpha else "not significant"
    return (
        f"Diebold-Mariano ({loss_for[metric]} loss, h={h}, HLN)\n"
        f"- n={n_used}  DM={stat:.4f}  p={p:.6f} ({sig} at alpha={alpha})\n"
        f"- mean loss differential (A-B)={mean_d:.6f}; lower loss: {winner}"
    )


@mcp.tool()
@handle_tool_error
def log_workflow_to_mlflow(
    ctx: Context,
    model_id: str,
    experiment: str = "py-tidymodels",
) -> str:
    """Log a fitted workflow's extract_outputs stats to MLflow (requires [mlflow])."""
    try:
        import mlflow
    except ImportError as exc:
        raise MCPToolError(
            "mlflow is not installed",
            "pip install -e '.[mlflow]'",
        ) from exc
    fit = ctx.lifespan_context.models.get(model_id)
    _, _, stats = fit.extract_outputs()
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=model_id) as run:
        for _, row in stats.iterrows():
            name = str(row.get("metric", "metric"))
            split = str(row.get("split", ""))
            key = f"{name}_{split}" if split else name
            val = row.get("value")
            if val is not None:
                try:
                    mlflow.log_metric(key, float(val))
                except (TypeError, ValueError):
                    continue
        return (
            f"Logged stats for {model_id} to MLflow run {run.info.run_id} (experiment={experiment})"
        )


@mcp.tool()
@handle_tool_error
def generate_model_card(
    ctx: Context,
    model_id: str,
    dataset_id: Optional[str] = None,
    title: str = "Model Card",
) -> str:
    """Render a Markdown model card (``ModelCard.from_workflow_fit``) for a stored fit.

    Optionally pass the training ``dataset_id`` to populate the training-data
    section. Requires the ``[mlflow]`` extra (the ``py_mlflow`` package imports MLflow).
    """
    try:
        from py_mlflow.model_card import ModelCard
    except ImportError as exc:
        raise MCPToolError("mlflow is not installed", "pip install -e '.[mlflow]'") from exc
    fit = ctx.lifespan_context.models.get(model_id)
    data = ctx.lifespan_context.datasets.get(dataset_id) if dataset_id else None
    card = ModelCard.from_workflow_fit(fit, data=data, title=title)
    return card.to_markdown()


@mcp.tool()
@handle_tool_error
def detect_data_drift(
    ctx: Context,
    reference_dataset_id: str,
    current_dataset_id: str,
    threshold: float = 0.05,
    method: str = "ks",
) -> str:
    """Per-feature drift p-values between a reference and a current dataset.

    ``method`` is ``"ks"`` (Kolmogorov-Smirnov) or ``"simple"`` (mean/spread tests).
    A feature drifts when its p-value falls below ``threshold``. Requires the
    ``[mlflow]`` extra (``py_mlflow.monitoring`` imports MLflow).
    """
    try:
        from py_mlflow.monitoring import detect_data_drift as _detect
    except ImportError as exc:
        raise MCPToolError("mlflow is not installed", "pip install -e '.[mlflow]'") from exc
    if method not in ("ks", "simple"):
        raise MCPToolError(f"Unknown method '{method}'", "Use 'ks' or 'simple'")
    if not 0 < threshold < 1:
        raise MCPToolError("threshold must be in (0, 1)", "Try 0.05")
    ref = ctx.lifespan_context.datasets.get(reference_dataset_id)
    cur = ctx.lifespan_context.datasets.get(current_dataset_id)
    res = _detect(ref, cur, threshold=threshold, method=method)
    summ = res["summary"]
    lines = [
        f"Data drift ({summ['method']}, threshold={summ['threshold']})",
        f"- features checked: {summ['n_features_checked']}; drifted: {summ['n_features_drifted']}",
        f"- drifted features: {', '.join(res['drifted_features']) or 'none'}",
    ]
    if res["drift_scores"]:
        lines += ["", "| feature | p_value | drifted |", "|---|---|---|"]
        for feat, d in sorted(res["drift_scores"].items()):
            lines.append(f"| {feat} | {d['score']:.4g} | {d['drifted']} |")
    return "\n".join(lines)


@mcp.tool()
@handle_tool_error
def generate_storyset(
    ctx: Context,
    model_ids: list[str],
    dataset_id: str,
    target_col: str,
    top_n: int = 5,
) -> str:
    """Compare ModelStory importance across several fitted models (StorySet)."""
    from py_story.story import ModelStory, StorySet

    data = ctx.lifespan_context.datasets.get(dataset_id)
    stories = {}
    for mid in model_ids:
        fit = ctx.lifespan_context.models.get(mid)
        story = ModelStory(fit, data, target_col)
        story.analyze_importance()
        stories[mid] = story
    ss = StorySet.from_stories(stories, target_col=target_col)
    try:
        comparison = ss.compare_importance()
    except Exception as exc:
        raise MCPToolError(
            "compare_importance failed",
            str(exc),
            "Check that each fitted model exposes importance on this dataset",
        ) from exc
    return dataframe_to_markdown(comparison, title="StorySet importance comparison")


@mcp.tool(output_schema=None)
@handle_tool_error
def plot_grouped_forecast_summary(
    ctx: Context,
    model_id: str,
    theme: str = "emerald_dark",
):
    """Themed grouped-forecast plot for a nested fit (``plot_forecast`` multi-panel).

    Returns a short text part plus an MCP image content block (PNG) when kaleido
    is installed; otherwise a text-only summary.
    """
    from py_mcp.serialization import image_result
    from py_mcp.tools.visualization import _fig_to_png
    from py_visualize import plot_forecast

    fit = ctx.lifespan_context.models.get(model_id)
    if not hasattr(fit, "group_fits"):
        raise MCPToolError("plot_grouped_forecast_summary requires a nested fit")
    outputs, _, _stats = fit.extract_outputs()
    n_groups = (
        outputs[fit.group_col].nunique()
        if hasattr(fit, "group_col") and fit.group_col in outputs.columns
        else len(getattr(fit, "group_fits", {}))
    )
    fig = plot_forecast(fit, theme=theme)
    png = _fig_to_png(fig)
    header = (
        f"Nested fit {model_id}: {len(getattr(fit, 'group_fits', {}))} group model(s), "
        f"{n_groups} group(s) in outputs. Theme: {theme}."
    )
    if png:
        return image_result(f"{header}\n\nGrouped forecast plot attached as an image.", png)
    return f"{header}\n\nInstall kaleido (`pip install kaleido`) to render the plot as an image."
