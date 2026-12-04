"""
Advanced MCP tools - nested modeling, reconciliation, backtesting, stacking,
conformal comparison, and model storytelling.
"""

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec
from py_story import variable_report as build_variable_report

logger = logging.getLogger("py_mcp.tools.advanced")


# ===========================================================================
# fit_nested_workflow
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_nested_workflow(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str,
    group_col: str,
    mode: Literal["nested", "global"] = "nested",
    model_params: Optional[dict] = None,
    per_group_prep: bool = True,
    min_group_size: int = 30,
    recipe_steps: Optional[list] = None,
) -> str:
    """Fit separate models per group (nested) or a single global model with group as predictor.

    This is the grouped/panel modeling tool. In 'nested' mode, a separate model
    is fitted for each unique value of group_col (e.g., one model per store).
    In 'global' mode, a single model is fitted with group_col as a predictor.

    Parameters
    ----------
    dataset_id : str
        ID of a dataset from load_dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".
    model_type : str
        Model type, e.g. "linear_reg", "boost_tree", "arima_reg".
    engine : str
        Engine backend, e.g. "sklearn", "xgboost".
    group_col : str
        Column name containing group identifiers (e.g., "store_id", "region").
    mode : str
        "nested" (per-group models) or "global" (single model with group predictor).
        Default "nested".
    model_params : dict, optional
        Model hyperparameters, e.g. {"trees": 100, "tree_depth": 5}.
        ``mode`` and ``quantile_levels`` in this dict are applied with
        ``set_mode`` and are not factory arguments. The tool's ``mode``
        argument is nested versus global, not the model mode.
    per_group_prep : bool
        If True (default), prepare recipe separately per group for nested mode.
    min_group_size : int
        Minimum samples per group for per-group preprocessing (default 30).
    recipe_steps : list, optional
        Recipe steps to apply, e.g. [{"step": "step_normalize", "columns": ["x1"]}].

    Returns
    -------
    str
        Model ID, per-group metrics, and group summary.
    """
    if mode not in ("nested", "global"):
        raise MCPToolError(
            f"Invalid mode '{mode}'",
            "Must be 'nested' or 'global'",
            "'nested' fits per-group models, 'global' fits one model with group as predictor",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)

    if group_col not in data.columns:
        raise MCPToolError(
            f"Group column '{group_col}' not found in dataset",
            f"Available columns: {list(data.columns)}",
            "Check the column name spelling",
        )

    groups = data[group_col].nunique()
    if groups < 2:
        raise MCPToolError(
            f"Group column '{group_col}' has only {groups} unique value(s)",
            "Need at least 2 groups for nested/global modeling",
            "Choose a column with multiple distinct values, or use build_and_fit_workflow for single-group modeling",
        )

    # Build model spec using factory function
    from py_mcp.tools.modeling import _import_model_func

    try:
        model_func = _import_model_func(model_type)
        spec = build_model_spec(model_func, engine, model_params, default_unknown=False)
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create model spec: {exc}",
            "Use list_models and list_engines to see valid options",
        ) from exc

    # Build workflow
    from py_workflows.workflow import Workflow

    wf = Workflow()
    if recipe_steps:
        from py_recipes.recipe import Recipe

        rec = Recipe(formula, data)
        for step_def in recipe_steps:
            step_name = step_def.get("step", "")
            # H-1: omitted/empty columns must be None so the step's default
            # selector (all_numeric_predictors + univariate fallback) applies.
            # An explicit [] resolves to zero columns -> silent no-op step.
            columns = step_def.get("columns") or None
            params = step_def.get("params", {})
            step_method = getattr(rec, step_name, None)
            if step_method is None:
                raise MCPToolError(
                    f"Unknown recipe step '{step_name}'",
                    "No method with that name exists on the Recipe class",
                    "Use list_recipe_steps to see available steps",
                )
            rec = step_method(columns, **params)
        wf = wf.add_recipe(rec)
    else:
        wf = wf.add_formula(formula)
    wf = wf.add_model(spec)

    # Fit
    try:
        if mode == "nested":
            wf_fit = wf.fit_nested(
                data,
                group_col=group_col,
                per_group_prep=per_group_prep,
                min_group_size=min_group_size,
            )
        else:
            wf_fit = wf.fit_global(data, group_col=group_col)
    except Exception as exc:
        raise MCPToolError(
            f"Fitting failed: {exc}",
            "Check your formula, model, and data are compatible",
            "Ensure each group has enough observations",
        ) from exc

    # Register
    metadata = {
        "formula": formula,
        "dataset_id": dataset_id,
        "group_col": group_col,
        "mode": mode,
        "groups": groups,
    }
    model_id = ctx.lifespan_context.models.register(
        fitted_object=wf_fit,
        model_type=model_type,
        engine=engine,
        metadata=metadata,
    )

    # Build result
    parts = [
        f"### Nested/Global Model Fitted Successfully",
        f"- **model_id**: `{model_id}`",
        f"- **Mode**: {mode}",
        f"- **Model**: {model_type} ({engine})",
        f"- **Formula**: `{formula}`",
        f"- **Group column**: `{group_col}` ({groups} groups)",
    ]

    # Per-group summary for nested
    if mode == "nested" and hasattr(wf_fit, "group_fits"):
        group_names = sorted(wf_fit.group_fits.keys())
        group_sizes = []
        for g in group_names:
            gdata = data[data[group_col] == g]
            group_sizes.append(len(gdata))

        summary_df = pd.DataFrame(
            {
                "group": group_names,
                "n_rows": group_sizes,
                "status": ["fitted"] * len(group_names),
            }
        )
        parts.append("")
        parts.append(dataframe_to_markdown(summary_df, title="Group Summary"))

    # Try to get overall metrics
    try:
        outputs, _, stats = wf_fit.extract_outputs()
        if stats is not None and not stats.empty:
            parts.append("")
            parts.append(dataframe_to_markdown(stats, title="Model Statistics"))
    except Exception:
        logger.debug("Error extracting outputs in fit_nested_workflow", exc_info=True)

    return "\n".join(parts)


# ===========================================================================
# forecast_nested
# ===========================================================================


@mcp.tool()
@handle_tool_error
def forecast_nested(
    ctx: Context,
    model_id: str,
    horizon: int = 30,
    include_intervals: bool = False,
    interval_alpha: float = 0.05,
) -> str:
    """Generate per-group forecasts from a nested (grouped) model.

    Works with NestedWorkflowFit objects created by fit_nested_workflow.
    For single-model forecasting, use generate_forecast instead.

    Parameters
    ----------
    model_id : str
        ID of a fitted nested model from fit_nested_workflow.
    horizon : int
        Number of steps to forecast per group (default 30).
    include_intervals : bool
        Whether to include prediction intervals (default False).
    interval_alpha : float
        Significance level for intervals, e.g. 0.05 for 95% intervals.

    Returns
    -------
    str
        Markdown table with per-group forecasts and summary.
    """
    wf_fit = ctx.lifespan_context.models.get(model_id)

    if not hasattr(wf_fit, "group_fits"):
        raise MCPToolError(
            "This model is not a nested/grouped model",
            "forecast_nested requires a NestedWorkflowFit from fit_nested_workflow",
            "For single-model forecasting, use generate_forecast instead",
        )

    if not hasattr(wf_fit, "forecast"):
        raise MCPToolError(
            "This nested model does not support forecast()",
            "Ensure the underlying models are time series models "
            "(e.g., arima_reg, prophet_reg, exp_smoothing)",
        )

    conf_level = (1 - interval_alpha) if include_intervals else None

    try:
        forecast_df = wf_fit.forecast(horizon=horizon, conf_level=conf_level)
    except Exception as exc:
        raise MCPToolError(
            "Nested forecast generation failed",
            str(exc),
            "Ensure all group models support forecast(). "
            "Time series engines (arima_reg, prophet_reg, etc.) are required. "
            "Multivariate models typically need future exogenous new_data.",
        ) from exc

    # Ultrareview MCP-FC-EMPTY: never report success for a zero-row forecast.
    if forecast_df is None or getattr(forecast_df, "empty", True):
        raise MCPToolError(
            "Nested forecast produced no rows",
            "Every group forecast failed or returned an empty frame",
            "Pass future exogenous data when the underlying formula/recipe "
            "requires predictors beyond the date column, or use univariate "
            "time-series models (e.g. arima_reg, exp_smoothing).",
        )

    groups = list(wf_fit.group_fits.keys())
    n_groups = len(groups)

    parts = [
        "### Nested Forecast",
        "",
        f"**Model**: `{model_id}`",
        f"**Groups**: {n_groups}",
        f"**Horizon**: {horizon} steps per group",
        f"**Total rows**: {len(forecast_df)}",
    ]

    if include_intervals and ".pred_lower" in forecast_df.columns:
        parts.append("**Intervals**: Yes (alpha={:.2f})".format(interval_alpha))

    parts.append("")
    parts.append(dataframe_to_markdown(forecast_df, max_rows=60, title="Forecast"))

    return "\n".join(parts)


# ===========================================================================
# reconcile_forecasts
# ===========================================================================


@mcp.tool()
@handle_tool_error
def reconcile_forecasts(
    ctx: Context,
    model_id: str,
    group_columns: list[str],
    method: Literal[
        "bottom_up", "top_down", "min_trace_ols", "min_trace_wls", "optimal"
    ] = "bottom_up",
    total_name: str = "Total",
    dataset_id: str = "",
) -> str:
    """Reconcile hierarchical forecasts to ensure coherence.

    Makes grouped forecasts coherent so that child forecasts sum to parent
    forecasts. Requires a fitted nested model (from fit_nested_workflow).

    Parameters
    ----------
    model_id : str
        ID of a fitted nested model from fit_nested_workflow.
    group_columns : list[str]
        Hierarchy levels from top to bottom, e.g. ["region", "store"].
    method : str
        Reconciliation method:
        - "bottom_up": Aggregate bottom-level forecasts upward
        - "top_down": Disaggregate using historical proportions
        - "min_trace_ols": MinTrace with OLS covariance
        - "min_trace_wls": MinTrace with WLS covariance
        - "optimal": Optimal combination reconciliation
        Default "bottom_up".
    total_name : str
        Name for the total/aggregate level (default "Total").
    dataset_id : str, optional
        ID of a dataset used only to build the hierarchy
        (``HierarchySpec.from_groups``). This does **not** generate new
        forecasts; pass ``new_data`` via a nested fit's ``reconcile()``
        in Python for OOS reconciliation. The model_id nested fit is
        reconciled in-sample unless it was already evaluated.

    Returns
    -------
    str
        Reconciled forecasts with coherence verification.
    """
    method_map = {
        "bottom_up": "BottomUp",
        "top_down": "TopDown",
        "min_trace_ols": "MinTrace_ols",
        "min_trace_wls": "MinTrace_wls",
        "optimal": "OptimalCombination",
    }
    if method not in method_map:
        raise MCPToolError(
            f"Invalid reconciliation method '{method}'",
            f"Must be one of: {', '.join(sorted(method_map.keys()))}",
            "Use 'bottom_up' for simplest approach, 'min_trace_ols' for optimal accuracy",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    metadata = ctx.lifespan_context.models.get_metadata(model_id)

    # Verify this is a nested model
    if not hasattr(wf_fit, "group_fits") and not hasattr(wf_fit, "reconcile"):
        raise MCPToolError(
            "Model is not a nested/grouped model",
            "reconcile_forecasts requires a model fitted with fit_nested_workflow",
            "Fit a nested model first using fit_nested_workflow with mode='nested'",
        )

    # Build hierarchy
    try:
        from py_reconcile import HierarchySpec

        # Get data for hierarchy construction
        if dataset_id:
            data = ctx.lifespan_context.datasets.get(dataset_id)
        elif metadata.get("dataset_id"):
            data = ctx.lifespan_context.datasets.get(metadata["dataset_id"])
        else:
            raise MCPToolError(
                "No dataset available for hierarchy construction",
                "Provide a dataset_id parameter",
            )

        hierarchy = HierarchySpec.from_groups(
            data=data,
            levels=group_columns,
            total_name=total_name,
        )
    except ImportError:
        raise MCPToolError(
            "py_reconcile package not available",
            "Install with: pip install -e .",
        )
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Failed to build hierarchy: {exc}",
            f"Check that group_columns {group_columns} exist in the dataset",
        ) from exc

    # Build reconciliation method
    try:
        from py_reconcile import BottomUp, TopDown, MinTrace, OptimalCombination

        method_key = method_map[method]
        if method_key == "BottomUp":
            recon_method = BottomUp()
        elif method_key == "TopDown":
            recon_method = TopDown()
        elif method_key.startswith("MinTrace"):
            variant = method_key.split("_")[1]
            recon_method = MinTrace(variant=variant)
        elif method_key == "OptimalCombination":
            recon_method = OptimalCombination()
        else:
            raise MCPToolError(
                f"Unknown reconciliation method: {method}",
                f"Valid methods are: bottom_up, top_down, min_trace_ols, min_trace_wls, optimal",
                "Use reconcile_forecasts with a valid method parameter.",
            )
    except ImportError:
        raise MCPToolError(
            "py_reconcile methods not available",
            "Install with: pip install -e .",
        )

    # Reconcile.
    #
    # Prefer the manual path: pivot the nested model's observation-level
    # ``extract_outputs`` into a wide base-forecast DataFrame keyed by the
    # hierarchy series names, then call py_reconcile.reconcile() directly.
    # extract_outputs() yields long records (group / fitted / forecast /
    # split / ...), so we build the wide series matrix here rather than handing
    # the long frame straight to reconcile() (which expects hierarchy columns).
    try:
        from py_reconcile import reconcile

        outputs, _, _ = wf_fit.extract_outputs()

        if "group" not in outputs.columns:
            raise MCPToolError(
                "Nested model outputs lack a 'group' column",
                "extract_outputs() must return per-group rows for reconciliation",
                "Refit with fit_nested_workflow(mode='nested').",
            )

        # Choose the per-group value column: prefer out-of-sample forecasts,
        # fall back to in-sample fitted values.
        value_col = None
        if "forecast" in outputs.columns and outputs["forecast"].notna().any():
            value_col = "forecast"
        elif "fitted" in outputs.columns and outputs["fitted"].notna().any():
            value_col = "fitted"
        else:
            raise MCPToolError(
                "Nested model outputs contain no 'forecast' or 'fitted' values",
                "Cannot build base forecasts for reconciliation",
                "Ensure the nested model produced predictions.",
            )

        # Build per-group bottom-level series.
        group_series: dict[str, np.ndarray] = {}
        for group_name, group_df in outputs.groupby("group"):
            vals = group_df[value_col].dropna()
            if len(vals) == 0 and value_col == "forecast" and "fitted" in group_df.columns:
                vals = group_df["fitted"].dropna()
            if len(vals) > 0:
                group_series[str(group_name)] = vals.to_numpy()

        if not group_series:
            raise MCPToolError(
                "No per-group forecast values found in nested model outputs",
                "Cannot build base forecasts for reconciliation",
                "Ensure the nested model produced predictions.",
            )

        # Align all series to the shortest length so columns share a row index.
        min_len = min(len(v) for v in group_series.values())
        group_series = {k: v[-min_len:] for k, v in group_series.items()}

        # Map each hierarchy bottom name to a per-group series.
        #
        # `hierarchy.bottom_names` (from HierarchySpec.from_groups) are
        # "<level0>/<level1>/.../<leaf>" paths, but the nested fit's
        # `group_series` is keyed only by the raw (single-column) group
        # value used to fit each group -- i.e. the leaf segment. Match
        # the full name first, then fall back to an EXACT match on the
        # leaf segment (text after the last "/"). Do not fall back to
        # substring/endswith containment: group labels are frequently
        # substrings of one another (e.g. "1" vs "10"), which makes that
        # kind of matching ambiguous and iteration-order-dependent, so it
        # can silently assign the wrong group's forecast to a leaf.
        bottom_names = list(hierarchy.bottom_names)
        bottom_arrays: dict[str, np.ndarray] = {}
        for bn in bottom_names:
            if bn in group_series:
                bottom_arrays[bn] = group_series[bn]
            else:
                leaf = bn.rsplit("/", 1)[-1]
                if leaf in group_series:
                    bottom_arrays[bn] = group_series[leaf]
                else:
                    raise MCPToolError(
                        f"Hierarchy bottom series '{bn}' has no matching group forecast",
                        f"Available group forecasts: {sorted(group_series.keys())}",
                        "Ensure group_columns align with the fitted group values.",
                    )

        # Build the full base-forecast matrix (bottom + aggregated levels)
        # using the hierarchy summing matrix S.
        base_dict: dict[str, np.ndarray] = {}
        for i, name in enumerate(hierarchy.names):
            s_row = hierarchy.S[i]
            vals = np.zeros(min_len)
            for j, bn in enumerate(bottom_names):
                vals = vals + s_row[j] * bottom_arrays[bn]
            base_dict[name] = vals

        base_df = pd.DataFrame({name: base_dict[name] for name in hierarchy.names})

        result = reconcile(
            base_forecasts=base_df,
            hierarchy=hierarchy,
            method=recon_method,
        )
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Reconciliation failed: {exc}",
            "Check that the hierarchy matches the model's group structure",
        ) from exc

    # Format output
    parts = [
        f"### Reconciled Forecasts",
        f"**Model**: `{model_id}`",
        f"**Method**: {method}",
        f"**Hierarchy levels**: {' > '.join(group_columns)}",
        f"**Total name**: {total_name}",
    ]

    if result.forecasts is not None and not result.forecasts.empty:
        parts.append("")
        parts.append(
            dataframe_to_markdown(result.forecasts, max_rows=50, title="Reconciled Forecasts")
        )

    coherent = result.coherence_check()
    parts.append(f"\n**Coherence check**: {'PASS' if coherent else 'FAIL'}")

    return "\n".join(parts)


# ===========================================================================
# run_backtest
# ===========================================================================


@mcp.tool()
@handle_tool_error
def run_backtest(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str,
    date_col: str,
    initial: str = "365 days",
    assess: str = "90 days",
    model_params: Optional[dict] = None,
    metrics: Optional[list[str]] = None,
    n_splits: Optional[int] = None,
) -> str:
    """Run a time series backtest using rolling-origin evaluation
    (``time_series_cv`` / ``fit_resamples``).

    This is **not** vintage/point-in-time backtesting. For ``VintageCV``
    use ``run_vintage_backtest``. The tool name is kept for compatibility.

    Evaluates model performance across multiple temporal train/test splits
    to assess how well the model generalizes over time.

    Parameters
    ----------
    dataset_id : str
        ID of a dataset from load_dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2".
    model_type : str
        Model type, e.g. "linear_reg", "arima_reg".
    engine : str
        Engine backend, e.g. "sklearn", "statsmodels".
    date_col : str
        Date column for temporal ordering.
    initial : str
        Training window size (default "365 days").
        Can be number of rows (e.g., "100") or time period.
    assess : str
        Test window size (default "90 days").
    model_params : dict, optional
        Model hyperparameters. ``mode`` and ``quantile_levels`` in this
        dict are applied with ``set_mode`` and are not factory arguments.
    metrics : list[str], optional
        Metrics to compute (default ["rmse", "mae", "mape"]).
    n_splits : int, optional
        Maximum number of CV splits (default: as many as data allows).

    Returns
    -------
    str
        Per-split metrics, overall summary, and trend analysis.
    """
    data = ctx.lifespan_context.datasets.get(dataset_id)

    if date_col not in data.columns:
        raise MCPToolError(
            f"Date column '{date_col}' not found in dataset",
            f"Available columns: {list(data.columns)}",
            "Check the column name spelling",
        )

    if metrics is None:
        metrics = ["rmse", "mae", "mape"]

    # Build model spec and workflow
    from py_mcp.tools.modeling import _import_model_func
    from py_workflows.workflow import Workflow

    try:
        model_func = _import_model_func(model_type)
        spec = build_model_spec(model_func, engine, model_params, default_unknown=False)
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create model spec: {exc}",
            "Use list_models and list_engines to see valid options",
        ) from exc

    wf = Workflow().add_formula(formula).add_model(spec)

    # Create time series CV splits
    from py_rsample.time_series_cv import time_series_cv

    try:
        # Parse initial/assess - try as int first, then as time period
        def _parse_window(val):
            try:
                return int(val)
            except ValueError:
                return val

        splits = time_series_cv(
            data,
            date_column=date_col,
            initial=_parse_window(initial),
            assess=_parse_window(assess),
            slice_limit=n_splits,
        )
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create CV splits: {exc}",
            "Check that the date column is valid and data has enough rows",
        ) from exc

    # Build metric set
    import py_yardstick.metrics as ym

    metric_funcs = []
    for m in metrics:
        fn = getattr(ym, m, None)
        if fn is None:
            raise MCPToolError(
                f"Unknown metric '{m}'",
                "Use list_metrics to see available metrics",
            )
        metric_funcs.append(fn)

    try:
        metric_fn = ym.metric_set(*metric_funcs)
    except Exception as exc:
        raise MCPToolError(
            f"Invalid metrics: {exc}",
            "Use list_metrics to see available metrics",
        ) from exc

    # Run backtest using fit_resamples
    from py_tune.tune import fit_resamples

    try:
        results = fit_resamples(wf, splits, metric_fn)
    except Exception as exc:
        raise MCPToolError(
            f"Backtest failed: {exc}",
            "Check model/data compatibility and ensure enough data for the specified windows",
        ) from exc

    # Collect metrics
    try:
        metrics_df = results.collect_metrics()
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect metrics: {exc}",
        ) from exc

    # Format output
    n_folds = len(splits) if hasattr(splits, "__len__") else "unknown"
    parts = [
        f"### Backtest Results",
        f"**Model**: {model_type} ({engine})",
        f"**Formula**: `{formula}`",
        f"**Date column**: {date_col}",
        f"**Initial window**: {initial}",
        f"**Assessment window**: {assess}",
        f"**Number of splits**: {n_folds}",
        "",
    ]

    # Summary metrics
    if not metrics_df.empty:
        parts.append(dataframe_to_markdown(metrics_df, title="Metrics Summary"))

    # Show best results
    try:
        best_metric = metrics[0] if metrics else "rmse"
        best = results.show_best(metric=best_metric, n=1)
        if best is not None and not best.empty:
            parts.append("")
            parts.append(dataframe_to_markdown(best, title="Best Configuration"))
    except Exception:
        logger.debug("Error showing best backtest results", exc_info=True)

    return "\n".join(parts)


# ===========================================================================
# compare_conformal_methods
# ===========================================================================


@mcp.tool()
@handle_tool_error
def compare_conformal_methods(
    ctx: Context,
    model_ids: list[str],
    dataset_id: str,
    alpha: float = 0.05,
    method: Literal["auto", "split", "cv+", "jackknife+", "enbpi"] = "auto",
) -> str:
    """Compare conformal prediction intervals across multiple fitted models.

    Evaluates interval width, coverage, and efficiency for each model,
    helping choose the model with the best uncertainty quantification.

    Parameters
    ----------
    model_ids : list[str]
        List of model IDs to compare (from build_and_fit_workflow or fit_nested_workflow).
    dataset_id : str
        ID of a dataset to evaluate on.
    alpha : float
        Significance level (default 0.05 for 95% intervals).
    method : str
        Conformal method: "auto", "split", "cv+", "jackknife+", or "enbpi".

    Returns
    -------
    str
        Comparison table ranking models by interval width and coverage.
    """
    if not model_ids or len(model_ids) < 2:
        raise MCPToolError(
            "Need at least 2 model IDs for comparison",
            "Provide a list of model IDs from build_and_fit_workflow",
        )

    if not 0 < alpha < 1:
        raise MCPToolError(
            f"Invalid alpha={alpha}",
            "alpha must be between 0 and 1 (exclusive)",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)
    results = []

    for mid in model_ids:
        wf_fit = ctx.lifespan_context.models.get(mid)
        metadata = ctx.lifespan_context.models.get_metadata(mid)

        if not hasattr(wf_fit, "conformal_predict"):
            results.append(
                {
                    "model_id": mid,
                    "model_type": metadata.get("model_type", "unknown"),
                    "status": "no conformal support",
                    "avg_width": np.nan,
                    "median_width": np.nan,
                    "coverage": np.nan,
                }
            )
            continue

        try:
            preds = wf_fit.conformal_predict(data, alpha=alpha, method=method)

            if ".pred_lower" in preds.columns and ".pred_upper" in preds.columns:
                widths = preds[".pred_upper"] - preds[".pred_lower"]
                avg_width = widths.mean()
                med_width = widths.median()

                # Check coverage
                formula = metadata.get("formula", "")
                outcome_col = formula.split("~")[0].strip()
                coverage = np.nan
                if outcome_col in data.columns:
                    truth = data[outcome_col].values
                    lower = preds[".pred_lower"].values
                    upper = preds[".pred_upper"].values
                    # Align lengths when recipe drops rows (e.g., step_lag/step_naomit).
                    # M-4 (ultra review 2026-06-10): rows are dropped from the HEAD of
                    # the data, so surviving predictions correspond to the LAST rows --
                    # truth must be tail-aligned, otherwise the reported empirical
                    # coverage is computed on mismatched (truth, interval) pairs.
                    min_cov_len = min(len(truth), len(lower), len(upper))
                    truth = truth[-min_cov_len:]
                    lower = lower[-min_cov_len:]
                    upper = upper[-min_cov_len:]
                    covered = np.sum((truth >= lower) & (truth <= upper))
                    coverage = covered / len(truth) * 100

                results.append(
                    {
                        "model_id": mid,
                        "model_type": metadata.get("model_type", "unknown"),
                        "status": "ok",
                        "avg_width": avg_width,
                        "median_width": med_width,
                        "coverage": coverage,
                    }
                )
            else:
                results.append(
                    {
                        "model_id": mid,
                        "model_type": metadata.get("model_type", "unknown"),
                        "status": "no intervals in output",
                        "avg_width": np.nan,
                        "median_width": np.nan,
                        "coverage": np.nan,
                    }
                )
        except Exception as exc:
            results.append(
                {
                    "model_id": mid,
                    "model_type": metadata.get("model_type", "unknown"),
                    "status": f"error: {str(exc)[:60]}",
                    "avg_width": np.nan,
                    "median_width": np.nan,
                    "coverage": np.nan,
                }
            )

    comparison_df = pd.DataFrame(results)
    # Sort: narrowest intervals first (best), among those with valid coverage
    comparison_df = comparison_df.sort_values("avg_width", na_position="last")

    confidence_pct = (1 - alpha) * 100
    parts = [
        f"### Conformal Method Comparison",
        f"**Models compared**: {len(model_ids)}",
        f"**Dataset**: `{dataset_id}`",
        f"**Method**: {method} | **Target coverage**: {confidence_pct:.0f}%",
        "",
        dataframe_to_markdown(comparison_df, title="Comparison"),
    ]

    # Recommendation
    valid = comparison_df[comparison_df["status"] == "ok"]
    if not valid.empty:
        best = valid.iloc[0]
        parts.append("")
        parts.append(
            f"**Recommendation**: `{best['model_id']}` ({best['model_type']}) "
            f"has the narrowest intervals (avg width: {best['avg_width']:.4f}) "
            f"with {best['coverage']:.1f}% coverage"
        )

    return "\n".join(parts)


# ===========================================================================
# generate_model_story
# ===========================================================================


@mcp.tool()
@handle_tool_error
def generate_model_story(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    analyses: Optional[list[str]] = None,
    top_n: int = 10,
) -> str:
    """Generate a stakeholder-friendly explanation of a fitted model.

    Produces feature importance analysis, relationship descriptions,
    and interaction effects in plain language. Useful for communicating
    model behavior to non-technical audiences.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    dataset_id : str, optional
        ID of dataset. If empty, uses training dataset from model metadata.
    analyses : list[str], optional
        Analyses to include. Default: ["importance", "relationships"].
        Options: "importance", "relationships", "interactions", "causal".
    top_n : int
        Number of top features to highlight (default 10).

    Returns
    -------
    str
        Markdown report with feature importance, relationships, and insights.
    """
    valid_analyses = {"importance", "relationships", "interactions", "causal"}
    if analyses is None:
        analyses = ["importance", "relationships"]

    invalid = [a for a in analyses if a not in valid_analyses]
    if invalid:
        raise MCPToolError(
            f"Invalid analyses: {invalid}",
            f"Must be from: {', '.join(sorted(valid_analyses))}",
        )

    wf_fit = ctx.lifespan_context.models.get(model_id)
    metadata = ctx.lifespan_context.models.get_metadata(model_id)

    # Get data
    if dataset_id:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    elif metadata.get("dataset_id"):
        try:
            data = ctx.lifespan_context.datasets.get(metadata["dataset_id"])
        except KeyError:
            raise MCPToolError(
                "No dataset available for model story",
                "The training dataset is no longer in the registry",
                "Provide a dataset_id explicitly",
            )
    else:
        raise MCPToolError(
            "No dataset provided for model story",
            "Provide a dataset_id parameter",
        )

    # Determine target column
    formula = metadata.get("formula", "")
    target_col = formula.split("~")[0].strip() if "~" in formula else ""
    if not target_col or target_col not in data.columns:
        raise MCPToolError(
            f"Could not determine target column from formula '{formula}'",
            "Ensure the model was fitted with a valid formula",
        )

    # Create ModelStory
    try:
        from py_story.story import ModelStory

        story = ModelStory(
            fit=wf_fit,
            data=data,
            target_col=target_col,
        )
    except ImportError:
        raise MCPToolError(
            "py_story package not available",
            "Install with: pip install -e .",
        )
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create model story: {exc}",
        ) from exc

    parts = [
        f"### Model Story",
        f"**Model**: `{model_id}` ({metadata.get('model_type', 'unknown')})",
        f"**Target**: {target_col}",
        f"**Dataset**: {len(data)} rows, {len(data.columns)} columns",
        "",
    ]

    # Feature importance
    if "importance" in analyses:
        try:
            importance_df = story.analyze_importance(top_n=top_n)
            if importance_df is not None and not importance_df.empty:
                parts.append(
                    dataframe_to_markdown(
                        importance_df.head(top_n), title=f"Top {top_n} Feature Importance"
                    )
                )
                parts.append("")
        except Exception as exc:
            logger.warning("Feature importance analysis failed: %s", exc, exc_info=True)
            parts.append(f"*Feature importance analysis failed: {exc}*\n")

    # Relationships
    if "relationships" in analyses:
        try:
            relationships = story.analyze_relationships(method="pdp")
            if relationships:
                parts.append("### Feature Relationships (Partial Dependence)")
                for feat, rel_df in list(relationships.items())[:top_n]:
                    if rel_df is not None and not rel_df.empty:
                        parts.append(f"\n**{feat}**:")
                        parts.append(dataframe_to_markdown(rel_df.head(10)))
                parts.append("")
        except Exception as exc:
            logger.warning("Relationship analysis failed: %s", exc, exc_info=True)
            parts.append(f"*Relationship analysis failed: {exc}*\n")

    # Interactions
    if "interactions" in analyses:
        try:
            interactions_df = story.analyze_interactions(top_n=top_n)
            if interactions_df is not None and not interactions_df.empty:
                parts.append(
                    dataframe_to_markdown(interactions_df.head(top_n), title="Feature Interactions")
                )
                parts.append("")
        except Exception as exc:
            logger.warning("Interaction analysis failed: %s", exc, exc_info=True)
            parts.append(f"*Interaction analysis failed: {exc}*\n")

    # Causal
    if "causal" in analyses:
        try:
            causal_df = story.distinguish_causal_predictive()
            if causal_df is not None and not causal_df.empty:
                parts.append(
                    dataframe_to_markdown(causal_df, title="Causal vs Predictive Features")
                )
                parts.append("")
        except Exception as exc:
            logger.warning("Causal analysis failed: %s", exc, exc_info=True)
            parts.append(f"*Causal analysis failed: {exc}*\n")

    return "\n".join(parts)


# ===========================================================================
# fit_stacks
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_stacks(
    ctx: Context,
    model_ids: list[str],
    dataset_id: str,
    holdout_dataset_id: Optional[str] = None,
    penalty: float = 0.01,
    mixture: float = 1.0,
    non_negative: bool = True,
) -> str:
    """Create a stacked ensemble from multiple fitted models.

    Fits an elastic net meta-learner on base-model predictions and returns
    blend weights showing each model's contribution.

    **Important — avoiding inflated metrics**: When ``holdout_dataset_id`` is
    omitted the meta-learner is fit on in-sample predictions (the same data
    used to train the base models).  This inflates reported ensemble metrics
    and weights learned on in-sample predictions are unreliable.  Supply a
    separate held-out dataset via ``holdout_dataset_id`` so that performance
    metrics are computed on unseen data, or use the dedicated out-of-fold
    stacking API: ``py_stacks.stacks().add_candidates().blend_predictions()``.

    Parameters
    ----------
    model_ids : list[str]
        List of fitted model IDs to stack.
    dataset_id : str
        ID of the dataset used to fit the base models (used only to collect
        base-model predictions for weight estimation).
    holdout_dataset_id : str, optional
        ID of a separate holdout (test) dataset.  When provided, performance
        metrics (RMSE, MAE, R²) are computed on this dataset only, giving
        unbiased estimates.  When omitted, no performance metrics are shown.
    penalty : float
        Regularization strength for elastic net (default 0.01).
    mixture : float
        ElasticNet mixing: 1.0=Lasso, 0.0=Ridge, 0-1=mix (default 1.0).
    non_negative : bool
        If True (default), constrain blend weights to be non-negative.

    Returns
    -------
    str
        Model blend weights and, when ``holdout_dataset_id`` is supplied,
        out-of-sample performance metrics.
    """
    if not model_ids or len(model_ids) < 2:
        raise MCPToolError(
            "Need at least 2 model IDs for stacking",
            "Provide a list of model IDs from build_and_fit_workflow",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Collect predictions from each model
    predictions = {}
    for mid in model_ids:
        wf_fit = ctx.lifespan_context.models.get(mid)
        try:
            preds = wf_fit.predict(data)
            if ".pred" in preds.columns:
                predictions[mid] = preds[".pred"].values
        except Exception as exc:
            raise MCPToolError(
                f"Prediction failed for model '{mid}': {exc}",
                "Ensure all models are compatible with the dataset",
            ) from exc

    if len(predictions) < 2:
        raise MCPToolError(
            "Could not generate predictions from enough models",
            "Need at least 2 models with successful predictions",
        )

    # Get outcome column
    first_mid = model_ids[0]
    metadata = ctx.lifespan_context.models.get_metadata(first_mid)
    formula = metadata.get("formula", "")
    outcome_col = formula.split("~")[0].strip() if "~" in formula else ""

    if not outcome_col or outcome_col not in data.columns:
        raise MCPToolError(
            "Could not determine target column",
            "Ensure models were fitted with a valid formula",
        )

    # Align prediction lengths.
    # BUG-002 family: recipes drop LEADING warm-up rows (lag/naomit), so each
    # model's predictions correspond to the TAIL of the data. Tail-align every
    # array (and the truth) to the shortest length so predictions and observed
    # targets are paired on the same rows (head-slicing would misalign them).
    min_len = min(len(v) for v in predictions.values())
    min_len = min(min_len, len(data))

    # Build prediction matrix
    pred_matrix = pd.DataFrame({mid: preds[-min_len:] for mid, preds in predictions.items()})
    truth = data[outcome_col].values[-min_len:]

    # Fit elastic net meta-learner
    try:
        from sklearn.linear_model import ElasticNet
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        X = scaler.fit_transform(pred_matrix.values)

        # Use ElasticNet with non-negative constraint if requested
        if non_negative:
            enet = ElasticNet(
                alpha=penalty,
                l1_ratio=mixture,
                positive=True,
                max_iter=10000,
                random_state=42,
            )
        else:
            enet = ElasticNet(
                alpha=penalty,
                l1_ratio=mixture,
                max_iter=10000,
                random_state=42,
            )

        enet.fit(X, truth)
        weights = enet.coef_

        # Normalize to sum to 1
        total = np.abs(weights).sum()
        if total > 0:
            norm_weights = np.abs(weights) / total
        else:
            norm_weights = np.ones(len(weights)) / len(weights)

    except Exception as exc:
        raise MCPToolError(
            f"Stacking meta-learner failed: {exc}",
            "Try adjusting penalty or mixture parameters",
        ) from exc

    # Build weights DataFrame
    weights_df = pd.DataFrame(
        {
            "model_id": list(predictions.keys()),
            "raw_weight": weights,
            "normalized_weight": norm_weights,
        }
    )
    weights_df = weights_df.sort_values("normalized_weight", ascending=False)

    # Compute ensemble predictions and metrics
    weight_sum = weights.sum()
    if weight_sum == 0:
        weight_sum = 1.0
    ensemble_preds = pred_matrix.values @ weights / weight_sum

    def _calc_metrics(y_true, y_pred):
        """Calculate basic metrics as scalars."""
        residuals = y_true - y_pred
        n = len(residuals)
        mse = np.mean(residuals**2)
        m_rmse = np.sqrt(mse)
        m_mae = np.mean(np.abs(residuals))
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        m_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return m_rmse, m_mae, m_r2

    parts = [
        "### Stacking Ensemble Results",
        "",
        f"**Models stacked**: {len(model_ids)}",
        f"**Penalty**: {penalty} | **Mixture**: {mixture} | **Non-negative**: {non_negative}",
        f"**Weight-estimation observations**: {min_len}",
        "",
        dataframe_to_markdown(weights_df, title="Model Weights"),
        "",
    ]

    # Compute performance metrics only on the holdout dataset to avoid
    # in-sample inflation.  When no holdout is provided, surface a clear
    # note directing users to the OOF stacking API instead of reporting
    # misleading in-sample numbers.
    if holdout_dataset_id is not None:
        try:
            holdout_data = ctx.lifespan_context.datasets.get(holdout_dataset_id)
        except Exception as exc:
            raise MCPToolError(
                f"Could not retrieve holdout dataset '{holdout_dataset_id}': {exc}",
                "Pass a valid dataset_id that was previously uploaded.",
            ) from exc

        # Collect holdout predictions for each base model
        holdout_preds: dict[str, np.ndarray] = {}
        for mid in model_ids:
            wf_fit = ctx.lifespan_context.models.get(mid)
            try:
                hp = wf_fit.predict(holdout_data)
                if ".pred" in hp.columns:
                    holdout_preds[mid] = hp[".pred"].values
            except Exception as exc:
                raise MCPToolError(
                    f"Holdout prediction failed for model '{mid}': {exc}",
                    "Ensure all models are compatible with the holdout dataset",
                ) from exc

        if len(holdout_preds) < 2:
            raise MCPToolError(
                "Could not generate holdout predictions from enough models",
                "Need at least 2 models with successful holdout predictions",
            )

        # Get holdout outcome
        if not outcome_col or outcome_col not in holdout_data.columns:
            raise MCPToolError(
                "Target column not found in holdout dataset",
                "Ensure holdout dataset has the same target column as training data",
            )

        # Tail-align (BUG-002): warm-up rows are dropped from the head, so the
        # holdout predictions and truth must be paired on the trailing rows.
        h_min_len = min(len(v) for v in holdout_preds.values())
        h_min_len = min(h_min_len, len(holdout_data))
        h_pred_matrix = pd.DataFrame({mid: p[-h_min_len:] for mid, p in holdout_preds.items()})
        h_truth = holdout_data[outcome_col].values[-h_min_len:]

        # Apply the fitted meta-learner weights to holdout predictions
        h_ensemble_preds = h_pred_matrix.values @ weights / (weights.sum() or 1.0)

        model_metrics = []
        for mid, preds_arr in holdout_preds.items():
            m_rmse, m_mae, m_r2 = _calc_metrics(h_truth, preds_arr[-h_min_len:])
            model_metrics.append({"model_id": mid, "rmse": m_rmse, "mae": m_mae, "r_squared": m_r2})

        ens_rmse, ens_mae, ens_r2 = _calc_metrics(h_truth, h_ensemble_preds)
        model_metrics.append(
            {"model_id": "ENSEMBLE", "rmse": ens_rmse, "mae": ens_mae, "r_squared": ens_r2}
        )
        metrics_df = pd.DataFrame(model_metrics)

        parts += [
            f"**Holdout observations**: {h_min_len}",
            "",
            dataframe_to_markdown(metrics_df, title="Out-of-Sample Performance"),
            "",
        ]

        individual_best_rmse = min(m["rmse"] for m in model_metrics[:-1])
        if ens_rmse < individual_best_rmse:
            improvement = (1 - ens_rmse / individual_best_rmse) * 100
            parts.append(
                f"**Ensemble improves RMSE by {improvement:.1f}% over best individual model (holdout)**"
            )
        else:
            parts.append(
                "*Ensemble did not improve over best individual model on holdout. Consider different penalty/mixture.*"
            )
    else:
        parts += [
            "> **Note — no performance metrics shown**: Stacking weights were estimated from "
            "in-sample predictions.  Reporting in-sample metrics would overstate ensemble "
            "performance.  To get unbiased metrics either:",
            ">",
            "> 1. Re-run with `holdout_dataset_id` pointing to a separate test dataset, or",
            "> 2. Use the out-of-fold stacking API: "
            "`py_stacks.stacks().add_candidates().blend_predictions()`.",
        ]

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def variable_report(
    ctx: Context,
    dataset_id: str,
    var: str,
    target: str = "",
    date_col: str = "",
    group_col: str = "",
) -> str:
    """Write a one-page EDA pack for one column.

    The page covers the distribution, an Augmented Dickey-Fuller check,
    the autocorrelation function, the relationship to an optional target,
    and is returned as HTML. It describes the observed series and does not
    fit a model.

    Parameters
    ----------
    dataset_id : str
        Registered dataset id.
    var : str
        Column to describe.
    target : str, optional
        Outcome column for the relationship section.
    date_col : str, optional
        Datetime column used to order the series before ACF and ADF.
    group_col : str, optional
        Panel id. Stationarity is reported per group and the ACF uses the
        largest group.

    Returns
    -------
    str
        Self-contained HTML with section ids distribution, stationarity,
        acf, target-relationship, and selection-votes.
    """
    try:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    except KeyError as exc:
        raise MCPToolError(
            "Dataset '%s' not found in the registry" % dataset_id,
            str(exc),
            "Use load_dataset first, then pass the returned dataset_id.",
        ) from exc
    try:
        return build_variable_report(
            data,
            var,
            target=target or None,
            date_col=date_col or None,
            group_col=group_col or None,
            output="html",
        )
    except (ValueError, TypeError) as exc:
        raise MCPToolError(
            "Could not build a variable report for %r" % var,
            str(exc),
            "Check that var, target, date_col, and group_col are columns of the dataset.",
        ) from exc
