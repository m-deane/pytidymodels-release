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


def _dm_test_rows(fit, model_id: str, group: Optional[str]):
    """Scored test-split rows of one fit: ``key`` columns plus ``actual`` and ``pred``.

    Only ``split == "test"`` rows with a finite actual and prediction are kept;
    training rows never enter the test (their in-sample errors would favour the
    model that overfits). Returns ``(frame, group_used)``.
    """
    import numpy as np
    import pandas as pd

    outputs, _, _ = fit.extract_outputs()
    if "split" not in outputs.columns:
        raise MCPToolError(
            f"Model '{model_id}' has no split column in extract_outputs()",
            "Diebold-Mariano needs test-split predictions",
        )
    test = outputs[outputs["split"] == "test"]
    if "actuals" in test.columns and "fitted" in test.columns:
        actual = pd.to_numeric(test["actuals"], errors="coerce")
        pred = pd.to_numeric(test["fitted"], errors="coerce")
    elif "residuals" in test.columns:
        # No actual/fitted pair: carry the residual as the error with actual 0.
        actual = pd.to_numeric(test["residuals"], errors="coerce")
        pred = pd.Series(0.0, index=test.index)
    else:
        raise MCPToolError(f"Model '{model_id}' exposes no actuals/fitted or residuals")
    keep = np.isfinite(actual.to_numpy(dtype=float)) & np.isfinite(pred.to_numpy(dtype=float))
    frame = pd.DataFrame(
        {
            "date": test["date"].to_numpy() if "date" in test.columns else None,
            "group": (
                test["group"].astype(str).to_numpy() if "group" in test.columns else "global"
            ),
            "actual": actual.to_numpy(dtype=float),
            "pred": pred.to_numpy(dtype=float),
        }
    )[keep].reset_index(drop=True)
    if frame.empty:
        raise MCPToolError(
            f"Model '{model_id}' has no test-split predictions",
            "Diebold-Mariano is run on held-out rows only, never on training residuals",
            "Fit with a test split (build_and_fit_workflow does) or call evaluate_model first",
        )
    groups = sorted(frame["group"].unique())
    if group is None:
        if len(groups) > 1:
            raise MCPToolError(
                "This fit has one model per group; choose a group",
                f"The test is run within one group and never pools them. Groups: {groups}",
            )
        group = groups[0]
    elif str(group) not in groups:
        raise MCPToolError(
            f"Group '{group}' has no test predictions for model '{model_id}'",
            f"Groups with test rows: {groups}",
        )
    return frame[frame["group"] == str(group)].reset_index(drop=True), str(group)


def _dm_pair(a, b, model_id_a: str, model_id_b: str):
    """Pair two models' test rows on date (row order only when no unique dates)."""
    import numpy as np
    import pandas as pd

    dated = a["date"].notna().all() and b["date"].notna().all()
    if dated and not a["date"].duplicated().any() and not b["date"].duplicated().any():
        only_a = set(a["date"]) - set(b["date"])
        only_b = set(b["date"]) - set(a["date"])
        if only_a or only_b:
            raise MCPToolError(
                "The two models were scored on different test rows",
                f"{model_id_a}: {len(a)} predictions, {model_id_b}: {len(b)}; "
                f"{len(only_a) + len(only_b)} dates are not shared",
                "Compare models evaluated on the same test window",
            )
        merged = a.merge(b, on="date", suffixes=("_a", "_b"))
        order = pd.to_datetime(merged["date"], errors="coerce")
        if order.notna().all():
            merged = merged.assign(_order=order).sort_values("_order", kind="stable")
        paired_on = "date"
    else:
        if len(a) != len(b):
            raise MCPToolError(
                "The two models were scored on different test rows",
                f"{model_id_a}: {len(a)} predictions, {model_id_b}: {len(b)}, and the rows "
                "have no unique date to pair them on",
            )
        merged = pd.DataFrame(
            {
                "actual_a": a["actual"].to_numpy(),
                "pred_a": a["pred"].to_numpy(),
                "actual_b": b["actual"].to_numpy(),
                "pred_b": b["pred"].to_numpy(),
            }
        )
        paired_on = "row order"
    if not np.allclose(merged["actual_a"], merged["actual_b"], rtol=1e-9, atol=1e-12):
        raise MCPToolError(
            "The two models were scored against different actual values on the test rows",
            "Different rows or a different outcome; their errors cannot be paired",
        )
    return merged.reset_index(drop=True), paired_on


@mcp.tool()
@handle_tool_error
def compare_models_diebold_mariano(
    ctx: Context,
    model_id_a: str,
    model_id_b: str,
    metric: str = "rmse",
    alpha: float = 0.05,
    h: int = 1,
    group: Optional[str] = None,
) -> str:
    """Diebold-Mariano test on two fitted models' test-split errors.

    Only ``split == "test"`` rows of ``extract_outputs()`` are used; training
    residuals never enter the test. The two models' rows are paired on
    ``date`` (row order only when the rows carry no unique date) within one
    group: a nested fit needs ``group`` unless it has a single group, and
    groups are never pooled. A fit with no test rows, rows that cannot be
    paired, or fewer than ``max(8, 2h)`` pairs is refused.

    The statistic is ``py_yardstick.forecast_eval.dm_test`` (Newey-West variance
    and the Harvey-Leybourne-Newbold correction). ``rmse`` and ``mse`` use
    squared loss. ``mae`` uses absolute loss. ``h`` is the forecast horizon
    and defaults to 1. The largest accepted horizon is 24, so the
    Newey-West loop stays small.
    """
    import numpy as np

    loss_for = {"rmse": "squared", "mse": "squared", "mae": "absolute"}
    if metric not in loss_for:
        raise MCPToolError(f"Unknown metric '{metric}'", "Use rmse, mse, or mae")
    if isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= 24:
        raise MCPToolError("h must be an integer from 1 to 24", "Use h=1 for one-step errors")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise MCPToolError("alpha must be between 0 and 1", "Try 0.05")

    fit_a = ctx.lifespan_context.models.get(model_id_a)
    fit_b = ctx.lifespan_context.models.get(model_id_b)
    rows_a, group_used = _dm_test_rows(fit_a, model_id_a, group)
    rows_b, _ = _dm_test_rows(fit_b, model_id_b, group_used if group is None else group)
    merged, paired_on = _dm_pair(rows_a, rows_b, model_id_a, model_id_b)
    n_pairs = len(merged)
    needed = max(8, 2 * h)
    if n_pairs < needed:
        raise MCPToolError(
            "Not enough paired test rows for Diebold-Mariano",
            f"h={h} needs at least {needed} paired test predictions; this pair has {n_pairs}",
            "Use a longer test window or a smaller h",
        )
    e1 = (merged["actual_a"] - merged["pred_a"]).to_numpy(dtype=float)
    e2 = (merged["actual_b"] - merged["pred_b"]).to_numpy(dtype=float)
    if np.array_equal(e1, e2):
        raise MCPToolError(
            f"The two models made identical predictions on all {n_pairs} test rows",
            "There is no difference to test",
        )
    try:
        table = dm_test(e1, e2, h=h, loss=loss_for[metric], hln=True)
    except ValueError as exc:
        raise MCPToolError("Diebold-Mariano could not be computed", str(exc)) from exc
    values = dict(zip(table["metric"], table["value"]))
    stat = float(values["dm_statistic"])
    p = float(values["p_value"])
    n_used = int(values["n"])
    mean_d = float(values["mean_loss_diff"])
    if not (math.isfinite(stat) and math.isfinite(p)):
        raise MCPToolError(
            "Diebold-Mariano could not be computed",
            f"The variance of the loss differential over {n_used} test rows is not positive",
        )
    winner = model_id_a if mean_d < 0 else model_id_b
    sig = "significant" if p < alpha else "not significant"
    return (
        f"Diebold-Mariano ({loss_for[metric]} loss, h={h}, HLN) on test-split rows\n"
        f"- n={n_used} test pairs (paired on {paired_on}, group={group_used})  "
        f"DM={stat:.4f}  p={p:.6f} ({sig} at alpha={alpha})\n"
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
