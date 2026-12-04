"""
Core modeling tools - build, fit, predict, extract, evaluate.

Provides the main workflow for creating models, making predictions,
extracting model outputs, and evaluating performance.
"""

import importlib
import logging
from typing import Optional

import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import csv_string_to_dataframe, dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec

logger = logging.getLogger("py_mcp.tools.modeling")


def _import_model_func(model_type: str):
    """Import and return a model specification function by name.

    Parameters
    ----------
    model_type : str
        e.g. 'linear_reg', 'boost_tree', 'rand_forest'

    Returns
    -------
    callable
        The model spec constructor function.

    Raises
    ------
    MCPToolError
        If the model module or function is not found.
    """
    try:
        mod = importlib.import_module(f"py_parsnip.models.{model_type}")
    except ModuleNotFoundError:
        raise MCPToolError(
            f"Unknown model_type '{model_type}'",
            "No module py_parsnip.models.{} exists".format(model_type),
            "Use list_models to see available model types",
        )
    func = getattr(mod, model_type, None)
    if func is None:
        raise MCPToolError(
            f"Module py_parsnip.models.{model_type} has no function '{model_type}'",
            "The module exists but the expected function is missing",
            "Check the model name spelling. Use list_models to see available model types",
        )
    return func


def _import_metric_func(name: str):
    """Import a single metric function from py_yardstick by name."""
    from py_yardstick import metrics as ym

    func = getattr(ym, name, None)
    if func is None:
        raise MCPToolError(
            f"Unknown metric '{name}'",
            "Not found in py_yardstick.metrics",
            "Use list_metrics to see available metrics",
        )
    return func


def _call_metric_set(ms, truth, estimate, train=None):
    """Call ``ms(truth, estimate)`` threading ``train`` when supported.

    metric_set results and individual scale-free metrics (mase/rmsse) accept a
    ``train`` keyword carrying the training-outcome series; plain metrics
    (rmse, mae, ...) do not. We only pass ``train`` when the callable can accept
    it so a mixed metric set never raises ``TypeError``.
    """
    if train is not None and len(train) > 0:
        import inspect

        try:
            sig = inspect.signature(ms)
            accepts_train = "train" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_train = False
        if accepts_train:
            return ms(truth, estimate, train=train)
    return ms(truth, estimate)


def _model_mode(obj) -> str:
    """Resolve a model's mode ('classification' or 'regression').

    Accepts a bare ``ModelSpec`` (checked directly via ``.mode``), a fitted
    ``WorkflowFit`` (via ``.fit.spec.mode``), or a ``NestedWorkflowFit`` (via
    the first group's ``WorkflowFit``). Mirrors R parsnip's convention where
    the prediction ``type`` a tool defaults to is derived from the model's
    mode rather than hard-coded to regression.

    Falls back to "regression" when the mode is unset/"unknown" or cannot be
    determined, preserving each tool's original regression-only behavior for
    every model that isn't classification.
    """
    mode = getattr(obj, "mode", None)
    if mode is None:
        fit = getattr(obj, "fit", None)
        spec = getattr(fit, "spec", None)
        if spec is None:
            group_fits = getattr(obj, "group_fits", None)
            if group_fits:
                first_fit = next(iter(group_fits.values()), None)
                spec = getattr(getattr(first_fit, "fit", None), "spec", None)
        mode = getattr(spec, "mode", None)
    return "classification" if mode == "classification" else "regression"


def _resolve_positive_class_column(prob_preds: pd.DataFrame, positive_class=1) -> str:
    """Resolve the positive-class probability column for probability metrics.

    py_yardstick's probability-based classification metrics (roc_auc, log_loss,
    brier_score) all take a single ``estimate_prob`` series for the *positive*
    class and default ``positive_class=1``, matching a ``.pred_1`` column from
    ``predict(type="prob")``. When the classifier's labels aren't literally
    named ``0``/``1``, fall back to the second of exactly two probability
    columns (sklearn's convention for the "positive" class in a binary
    ``predict_proba`` matrix).
    """
    candidate = f".pred_{positive_class}"
    if candidate in prob_preds.columns:
        return candidate
    pred_cols = [c for c in prob_preds.columns if c.startswith(".pred_")]
    if len(pred_cols) == 2:
        return pred_cols[-1]
    raise MCPToolError(
        f"Cannot resolve a positive-class probability column (looked for '{candidate}')",
        f"Available probability columns: {pred_cols}",
        "roc_auc/log_loss/brier_score require a binary classifier -- either a "
        "class literally named '1', or exactly two probability columns so the "
        "positive class can be inferred",
    )


def _build_recipe(formula: str, train_df: pd.DataFrame, recipe_steps: list[dict]):
    """Build an unprepped Recipe from a step specification list.

    The recipe is returned *without* calling prep() because Workflow.fit()
    handles prepping internally.

    Parameters
    ----------
    formula : str
        R-style formula, e.g. "y ~ x1 + x2".
    train_df : pd.DataFrame
        Training data (used as template for the Recipe).
    recipe_steps : list[dict]
        Each dict: {"step": "step_lag", "columns": ["col"], "params": {"lags": [1,7]}}

    Returns
    -------
    Recipe
        An unprepped Recipe to be added to a Workflow via add_recipe().
    """
    from py_recipes.recipe import Recipe

    rec = Recipe(formula, train_df)
    for step_spec in recipe_steps:
        step_name = step_spec.get("step")
        if not step_name:
            raise MCPToolError(
                "Recipe step missing 'step' key",
                "Each step dict must have a 'step' key",
                "Example: {'step': 'step_normalize', 'columns': ['x1']}. Use list_recipe_steps to see available steps",
            )
        # H-1: omitted/empty columns must be None so the step's default
        # selector (all_numeric_predictors + univariate fallback) applies.
        # An explicit [] resolves to zero columns -> silent no-op step.
        columns = step_spec.get("columns") or None
        params = step_spec.get("params", {})
        step_method = getattr(rec, step_name, None)
        if step_method is None:
            raise MCPToolError(
                f"Unknown recipe step '{step_name}'",
                "No method with that name exists on the Recipe class",
                "Use list_recipe_steps to see available steps",
            )
        rec = step_method(columns, **params)
    return rec


@mcp.tool()
@handle_tool_error
def list_registered_models(ctx: Context) -> str:
    """List all fitted models currently stored in the model registry.

    Shows model_id, model type, engine, formula, and age for each model.
    Use the model_id with predict, extract_outputs, evaluate, and other tools.

    Returns
    -------
    str
        Markdown table of registered models, or a message if empty.
    """
    models = ctx.lifespan_context.models.list_models()
    if not models:
        return "No models registered. Use `build_and_fit_workflow` or `fit_workflowset_models` to fit models."

    rows = []
    for m in models:
        meta = m.get("metadata", {})
        rows.append(
            {
                "model_id": m["model_id"],
                "model_type": m.get("model_type", ""),
                "engine": m.get("engine", ""),
                "formula": str(meta.get("formula", ""))[:50],
                "age_seconds": m.get("age_seconds", 0),
            }
        )

    df = pd.DataFrame(rows)
    parts = [
        f"### Registered Models ({len(rows)})",
        "",
        dataframe_to_markdown(df, title="Models"),
    ]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def build_and_fit_workflow(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str = "sklearn",
    model_params: Optional[dict] = None,
    recipe_steps: Optional[list] = None,
    test_prop: float = 0.2,
    date_column: Optional[str] = None,
    mode: Optional[str] = None,
    quantile_levels: Optional[str] = None,
) -> str:
    """Build a py-tidymodels Workflow, fit it on data, and store the result.

    Use for quick single-model fit. For multi-model comparison, use
    create_workflowset + fit_workflowset. For step-by-step assembly, use
    create_workflow + add_formula + add_model + fit_workflow.

    Creates a model specification, optionally adds recipe preprocessing steps,
    splits data into train/test, fits the workflow, computes basic test metrics,
    and registers the fitted workflow for later use.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".
    model_type : str
        Model type name, e.g. "linear_reg", "boost_tree", "rand_forest".
    engine : str
        Engine backend, e.g. "sklearn", "xgboost", "lightgbm".
    model_params : dict, optional
        Extra model hyperparameters, e.g. {"trees": 100}.
        ``mode`` and ``quantile_levels`` placed here are applied with
        ``set_mode`` and are not passed to the factory.
    recipe_steps : list[dict], optional
        Recipe steps as JSON list.  Each dict has keys "step", "columns", "params".
    test_prop : float
        Proportion of data reserved for testing (default 0.2).
    date_column : str, optional
        Name of the date column for time series splits.
    mode : str, optional
        ``regression``, ``classification``, ``censored``, or
        ``quantile regression``. Omit to keep the factory default.
        Quantile regression is supported on ``quantile_reg`` with
        ``sklearn`` and on ``boost_tree`` with LightGBM, XGBoost, or
        CatBoost.
    quantile_levels : str, optional
        Comma-separated probabilities in (0, 1), e.g. ``"0.1,0.5,0.9"``.
        Required when ``mode`` is ``quantile regression``.

    Returns
    -------
    str
        Markdown summary with model_id, formula, metrics, and data shapes.
    """
    # 1. Retrieve data
    df = ctx.lifespan_context.datasets.get(dataset_id)

    # Guard: test_prop bounds
    if not (0.0 < test_prop < 1.0):
        raise MCPToolError(
            f"Invalid test_prop={test_prop}",
            "test_prop must be strictly between 0.0 and 1.0 (exclusive)",
            "Common values: 0.2 (80/20 split), 0.3 (70/30 split)",
        )

    # Guard: minimum row count
    if len(df) < 10:
        raise MCPToolError(
            f"Dataset too small for fitting ({len(df)} rows)",
            "build_and_fit_workflow requires at least 10 rows",
            "Load a larger dataset or reduce preprocessing that removes rows",
        )

    # 2. Create model spec
    model_func = _import_model_func(model_type)
    try:
        spec = build_model_spec(
            model_func,
            engine,
            model_params,
            mode=mode,
            quantile_levels=quantile_levels,
        )
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create {model_type} with engine={engine}",
            str(exc),
            "Check model_params are valid for this model/engine. Use list_engines to see options. "
            "Quantile regression needs mode='quantile regression' and quantile_levels.",
        ) from exc

    # 3. Split data
    if date_column:
        if date_column not in df.columns:
            raise MCPToolError(
                f"Date column '{date_column}' not found in dataset",
                f"Available columns: {list(df.columns)}",
                "Check the date_column spelling, or omit date_column to use a "
                "plain positional split. initial_time_split silently ignores an "
                "unknown date_column and falls back to a positional split with "
                "no chronological-order validation, so this must be caught here "
                "instead of relying on the split call to fail.",
            )

        from py_rsample.initial_split import initial_time_split

        split = initial_time_split(df, prop=1 - test_prop, date_column=date_column)
        train_df = split.training()
        test_df = split.testing()
    else:
        n = int(len(df) * (1 - test_prop))
        train_df = df.iloc[:n].copy()
        test_df = df.iloc[n:].copy()

    # 4. Build workflow
    from py_workflows.workflow import Workflow

    wf = Workflow()

    if recipe_steps:
        recipe = _build_recipe(formula, train_df, recipe_steps)
        wf = wf.add_recipe(recipe)
    else:
        wf = wf.add_formula(formula)

    wf = wf.add_model(spec)

    # 5. Fit
    try:
        wf_fit = wf.fit(train_df)
    except Exception as exc:
        raise MCPToolError(
            f"Workflow fit failed for {model_type}/{engine}",
            str(exc),
            "Check that the formula is correct and data types are compatible with the model",
        ) from exc

    # 6. Evaluate on test data and compute basic metrics
    wf_fit = wf_fit.evaluate(test_df, inplace=True)

    # Classification models predict class labels (".pred_class") and score
    # against classification metrics; regression models keep the original
    # numeric (".pred") / rmse-mae-r_squared behavior. Mirrors R parsnip's
    # mode-derived prediction `type` default instead of hard-coding regression.
    mode = _model_mode(spec)
    outcome_col = formula.split("~")[0].strip()
    truth = test_df[outcome_col]

    if mode == "classification":
        from py_yardstick.metrics import accuracy, f_meas, metric_set, precision, recall

        preds = wf_fit.predict(test_df, type="class")
        pred_values = preds[".pred_class"]
        ms = metric_set(accuracy, precision, recall, f_meas)
    else:
        from py_yardstick.metrics import mae, metric_set, r_squared, rmse

        preds = wf_fit.predict(test_df)
        pred_values = preds[".pred"]
        ms = metric_set(rmse, mae, r_squared)

    # Align lengths (recipe steps like step_lag may drop rows)
    min_len = min(len(truth), len(pred_values))
    truth_aligned = truth.iloc[-min_len:].reset_index(drop=True)
    pred_aligned = pred_values.iloc[-min_len:].reset_index(drop=True)

    metrics_df = ms(truth_aligned, pred_aligned)

    # 7. Register fitted workflow
    model_id = ctx.lifespan_context.models.register(
        fitted_object=wf_fit,
        model_type=model_type,
        engine=engine,
        metadata={
            "formula": formula,
            "dataset_id": dataset_id,
            "date_column": date_column,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "recipe_steps": [s.get("step") for s in recipe_steps] if recipe_steps else [],
            "test_metrics": metrics_df.set_index("metric")["value"].to_dict(),
        },
    )

    # 8. Format response
    parts = [
        f"### Model Fitted Successfully",
        f"",
        f"**model_id**: `{model_id}`",
        f"**Model**: {model_type} / {engine}",
        f"**Formula**: `{formula}`",
        f"**Train rows**: {len(train_df)} | **Test rows**: {len(test_df)}",
    ]
    if recipe_steps:
        step_names = [s.get("step", "?") for s in recipe_steps]
        parts.append(f"**Recipe steps**: {', '.join(step_names)}")

    parts.append("")
    parts.append("#### Test Metrics")
    parts.append(dataframe_to_markdown(metrics_df))

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def predict_new_data(
    ctx: Context,
    model_id: str,
    dataset_id: str = "",
    csv_data: str = "",
) -> str:
    """Generate predictions from a fitted workflow on new data.

    Supply data via dataset_id (previously loaded) or csv_data (inline CSV string).
    Returns a markdown table of predictions (up to 50 rows).

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    dataset_id : str, optional
        ID of a loaded dataset to predict on.
    csv_data : str, optional
        Inline CSV string as alternative to dataset_id.

    Returns
    -------
    str
        Markdown table of predictions.
    """
    if not dataset_id and not csv_data:
        raise MCPToolError(
            "No data provided for prediction",
            "Must supply either dataset_id or csv_data",
            "Use list_registered_datasets to see available dataset IDs, or provide inline csv_data",
        )

    # Get fitted workflow
    wf_fit = ctx.lifespan_context.models.get(model_id)

    # Get data
    if dataset_id:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    else:
        data = csv_string_to_dataframe(csv_data)

    # Guard: empty prediction data
    if len(data) == 0:
        raise MCPToolError(
            "Prediction dataset has 0 rows",
            "Cannot generate predictions on an empty DataFrame",
            "Check that your dataset contains data using explore_dataset",
        )

    # Predict. Classification models default to type="class" (predicted
    # labels, column ".pred_class"); regression models keep the original
    # type="numeric" (column ".pred") -- mirrors R parsnip's mode-derived
    # prediction `type` default instead of hard-coding regression.
    mode = _model_mode(wf_fit)
    pred_type = "class" if mode == "classification" else "numeric"
    pred_col = ".pred_class" if mode == "classification" else ".pred"

    try:
        preds = wf_fit.predict(data, type=pred_type)
    except Exception as exc:
        raise MCPToolError(
            "Prediction failed",
            str(exc),
            "Check that the data has the same columns used during training",
        ) from exc

    # Combine with original data for context.
    # M-3 (ultra review 2026-06-10): recipe steps like step_lag + step_naomit
    # drop LEADING rows, so predictions correspond to the LAST rows of the
    # input data. Tail-align and pad leading rows with NaN (mirrors the
    # alignment in build_and_fit_workflow). The old head-slice
    # `values[:len(result)]` crashed when preds was shorter and truncated
    # the wrong end when it was longer.
    import numpy as np

    result = data.copy()
    pred_values = preds[pred_col].values
    n = len(result)
    if len(pred_values) >= n:
        result[pred_col] = pred_values[-n:]
    else:
        # Class labels may be non-numeric (str/object), so pad with an
        # object-dtype array rather than np.full(n, np.nan) (float64-only).
        if mode == "classification":
            padded = np.full(n, None, dtype=object)
        else:
            padded = np.full(n, np.nan)
        padded[n - len(pred_values) :] = pred_values
        result[pred_col] = padded

    parts = [
        f"### Predictions",
        f"**Model**: `{model_id}`",
        f"**Rows predicted**: {len(preds)}",
        "",
        dataframe_to_markdown(result, max_rows=50, title="Prediction Results"),
    ]
    return "\n".join(parts)


_DIAGNOSTIC_METRICS = {
    "durbin_watson",
    "shapiro_wilk_stat",
    "shapiro_wilk_p",
    "ljung_box_stat",
    "ljung_box_p",
    "breusch_pagan_stat",
    "breusch_pagan_p",
}

_DIAGNOSTIC_NOTES = {
    "durbin_watson": "~2 = no autocorrelation; <1.5 or >2.5 = concern",
    "shapiro_wilk_p": ">0.05 = residuals approximately normal",
    "ljung_box_p": ">0.05 = no significant autocorrelation",
    "breusch_pagan_p": ">0.05 = homoscedastic (constant variance)",
}


@mcp.tool()
@handle_tool_error
def extract_outputs(
    ctx: Context,
    model_id: str,
    include_diagnostics: bool = False,
) -> str:
    """Extract the three-DataFrame outputs from a fitted workflow.

    Use to get the three-DataFrame output (predictions, coefficients, statistics)
    from any fitted model. Results are cached for subsequent calls.

    Parameters
    ----------
    model_id : str
        ID of a fitted model.
    include_diagnostics : bool
        When True, appends a "Residual Diagnostics" section showing any
        diagnostic test statistics stored in the model stats DataFrame
        (durbin_watson, shapiro_wilk_stat/p, ljung_box_stat/p,
        breusch_pagan_stat/p) together with interpretation notes.
        Defaults to False.

    Returns
    -------
    str
        Markdown with three sections: Outputs, Coefficients, Statistics.
        When include_diagnostics=True, a fourth "Residual Diagnostics"
        section is appended when diagnostic metrics are available.
    """
    # Check cache first
    cached = ctx.lifespan_context.results.get(model_id)
    if cached is not None:
        outputs, coefficients, stats = cached
    else:
        wf_fit = ctx.lifespan_context.models.get(model_id)
        try:
            outputs, coefficients, stats = wf_fit.extract_outputs()
        except Exception as exc:
            raise MCPToolError(
                "extract_outputs() failed",
                str(exc),
                "The model may not support output extraction. Try predict() instead",
            ) from exc

        # Cache results
        ctx.lifespan_context.results.store(model_id, outputs, coefficients, stats)

    parts = [
        f"### Model Outputs for `{model_id}`",
        "",
    ]

    # Outputs section
    if outputs is not None and len(outputs) > 0:
        parts.append(dataframe_to_markdown(outputs, max_rows=50, title="Observation-Level Outputs"))
        parts.append("")

    # Coefficients section
    if coefficients is not None and len(coefficients) > 0:
        parts.append(dataframe_to_markdown(coefficients, title="Coefficients"))
        parts.append("")

    # Stats section
    if stats is not None and len(stats) > 0:
        parts.append(dataframe_to_markdown(stats, title="Model Statistics"))

    # Optional diagnostics section
    if include_diagnostics and stats is not None and len(stats) > 0:
        # stats may be wide (one row, metric names as columns) or long
        # (rows with 'metric' and 'value' columns — same shape as yardstick output)
        diag_rows: list[dict] = []

        if "metric" in stats.columns and "value" in stats.columns:
            # Long format: filter rows whose metric is a diagnostic metric
            mask = stats["metric"].isin(_DIAGNOSTIC_METRICS)
            diag_df = stats.loc[mask, ["metric", "value"]].copy()
            diag_rows = diag_df.to_dict(orient="records")
        else:
            # Wide format: each diagnostic metric is a column
            for col in _DIAGNOSTIC_METRICS:
                if col in stats.columns:
                    val = stats[col].iloc[0]
                    diag_rows.append({"metric": col, "value": val})

        if diag_rows:
            diag_table = pd.DataFrame(diag_rows, columns=["metric", "value"])

            # Attach interpretation notes as a third column where available
            diag_table["interpretation"] = diag_table["metric"].map(
                lambda m: _DIAGNOSTIC_NOTES.get(m, "")
            )

            parts.append("")
            parts.append("### Residual Diagnostics")
            parts.append("")
            parts.append(dataframe_to_markdown(diag_table, title="Diagnostic Metrics"))
            parts.append("")
            parts.append("**Interpretation guide:**")
            for metric, note in _DIAGNOSTIC_NOTES.items():
                parts.append(f"- **{metric}**: {note}")
        else:
            parts.append("")
            parts.append("### Residual Diagnostics")
            parts.append("")
            parts.append(
                "_No diagnostic metrics found in model stats. "
                "Diagnostic tests (Durbin-Watson, Shapiro-Wilk, Ljung-Box, "
                "Breusch-Pagan) are computed by engines that inherit from "
                "the statsmodels-based engine base class._"
            )

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def evaluate_model(
    ctx: Context,
    model_id: str,
    dataset_id: str,
    metrics: list[str] | None = None,
) -> str:
    """Evaluate a fitted model on a dataset using specified metrics.

    Parameters
    ----------
    model_id : str
        ID of a fitted model.
    dataset_id : str
        ID of a dataset containing actual outcomes.
    metrics : list[str], optional
        Metric names. Defaults to ["rmse", "mae", "r_squared"] for regression
        models and ["accuracy", "precision", "recall", "f_meas"] for
        classification models.

    Returns
    -------
    str
        Markdown table of metric results.
    """
    wf_fit = ctx.lifespan_context.models.get(model_id)
    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Classification models score against classification metrics using
    # predicted labels/probabilities instead of the regression numeric
    # default -- mirrors R parsnip's mode-derived prediction `type` default
    # instead of hard-coding regression.
    mode = _model_mode(wf_fit)

    # Resolve metric functions
    if metrics is None:
        metrics = (
            ["accuracy", "precision", "recall", "f_meas"]
            if mode == "classification"
            else ["rmse", "mae", "r_squared"]
        )

    metric_funcs = [_import_metric_func(name) for name in metrics]

    from py_yardstick.metrics import metric_set

    # Get outcome column from model metadata
    metadata = ctx.lifespan_context.models.get_metadata(model_id)
    formula = metadata.get("formula", "")
    outcome_col = formula.split("~")[0].strip()

    if outcome_col not in data.columns:
        raise MCPToolError(
            f"Outcome column '{outcome_col}' not found in dataset",
            f"Available columns: {list(data.columns)}",
            "Make sure the evaluation dataset contains the outcome variable",
        )

    truth = data[outcome_col]

    if mode == "classification":
        # Classification metrics split into two families with incompatible
        # `estimate` shapes: class-label metrics (accuracy, precision, ...)
        # take predicted labels; probability metrics (roc_auc, log_loss,
        # brier_score) take a predicted-probability column instead. Route
        # each requested metric to the prediction type it actually needs,
        # detected from its own second parameter name.
        import inspect

        prob_funcs, class_funcs = [], []
        for fn in metric_funcs:
            params = list(inspect.signature(fn).parameters)
            if len(params) > 1 and params[1] == "estimate_prob":
                prob_funcs.append(fn)
            else:
                class_funcs.append(fn)

        frames = []
        min_lens = []

        if class_funcs:
            try:
                class_preds = wf_fit.predict(data, type="class")
            except Exception as exc:
                raise MCPToolError(
                    "Prediction failed during evaluation",
                    str(exc),
                    "Check that the evaluation data has the same columns as training data",
                ) from exc
            pred_values = class_preds[".pred_class"]
            n = min(len(truth), len(pred_values))
            min_lens.append(n)
            truth_aligned = truth.iloc[-n:].reset_index(drop=True)
            pred_aligned = pred_values.iloc[-n:].reset_index(drop=True)
            frames.append(metric_set(*class_funcs)(truth_aligned, pred_aligned))

        if prob_funcs:
            try:
                prob_preds = wf_fit.predict(data, type="prob")
            except Exception as exc:
                raise MCPToolError(
                    "Probability prediction failed during evaluation",
                    str(exc),
                    "This model/engine may not support type='prob' predictions",
                ) from exc
            prob_col = _resolve_positive_class_column(prob_preds)
            pred_values = prob_preds[prob_col]
            n = min(len(truth), len(pred_values))
            min_lens.append(n)
            truth_aligned = truth.iloc[-n:].reset_index(drop=True)
            pred_aligned = pred_values.iloc[-n:].reset_index(drop=True)
            frames.append(metric_set(*prob_funcs)(truth_aligned, pred_aligned))

        # Recombine in the caller's originally requested metric order.
        order = {name: i for i, name in enumerate(metrics)}
        metrics_df = (
            pd.concat(frames, ignore_index=True)
            .assign(_sort_order=lambda d: d["metric"].map(order))
            .sort_values("_sort_order")
            .drop(columns="_sort_order")
            .reset_index(drop=True)
        )
        min_len = min(min_lens)
    else:
        ms = metric_set(*metric_funcs)

        # Get predictions
        try:
            preds = wf_fit.predict(data)
        except Exception as exc:
            raise MCPToolError(
                "Prediction failed during evaluation",
                str(exc),
                "Check that the evaluation data has the same columns as training data",
            ) from exc

        pred_values = preds[".pred"]

        # Align lengths
        min_len = min(len(truth), len(pred_values))
        truth_aligned = truth.iloc[-min_len:].reset_index(drop=True)
        pred_aligned = pred_values.iloc[-min_len:].reset_index(drop=True)

        # Resolve the training-outcome series so scale-free TS metrics (mase/rmsse)
        # can compute their naive scaling factor. The fitted workflow stores its raw
        # training data; pull the outcome column from it when available. When the
        # training series is genuinely unavailable, leave train=None — the metric set
        # then skips-with-warning rather than crashing the evaluation.
        train_outcome = None
        raw_train = getattr(wf_fit, "_raw_training_data", None)
        if raw_train is not None and outcome_col in raw_train.columns:
            train_outcome = raw_train[outcome_col].dropna().reset_index(drop=True)

        # Compute metrics, threading the training series only when the metric set
        # can accept it (mixed sets with plain rmse/mae must not raise TypeError).
        metrics_df = _call_metric_set(ms, truth_aligned, pred_aligned, train=train_outcome)

    parts = [
        f"### Evaluation Results",
        f"**Model**: `{model_id}`",
        f"**Dataset**: `{dataset_id}`",
        f"**Rows**: {len(data)} ({min_len} used after alignment)",
        "",
        dataframe_to_markdown(metrics_df, title="Metrics"),
    ]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def generate_forecast(
    ctx: Context,
    model_id: str,
    horizon: int = 30,
    frequency: str = "D",
    include_intervals: bool = False,
    interval_alpha: float = 0.05,
    new_data_id: str = "",
) -> str:
    """Generate h-step ahead forecasts from a fitted time series workflow.

    Use on a fitted time series model to generate h-step ahead forecasts.
    The model must have been trained on time series data. For non-time-series
    models, use the predict_new_data tool with new data instead.

    Parameters
    ----------
    model_id : str
        ID of a fitted model from build_and_fit_workflow.
    horizon : int
        Number of steps to forecast ahead (default 30).
    frequency : str
        Date frequency label for display purposes only (default "D" for daily).
        The actual forecast frequency is determined by the training data's
        date spacing. Common labels: "D" (daily), "W" (weekly), "M" (monthly).
    include_intervals : bool
        Whether to include prediction intervals (default False).
    interval_alpha : float
        Significance level for intervals, e.g. 0.05 for 95% intervals.
    new_data_id : str, optional
        Dataset ID containing future exogenous predictor values. The dataset
        must have exactly `horizon` rows with the same predictor columns
        as the training data. If empty, forecast auto-generates future dates.

    Returns
    -------
    str
        Markdown table of forecasted values with dates and optional intervals.
    """
    wf_fit = ctx.lifespan_context.models.get(model_id)

    # Guard: horizon bounds
    if horizon < 1:
        raise MCPToolError(
            f"Invalid horizon={horizon}",
            "horizon must be at least 1",
            "Specify a positive integer for the number of forecast steps",
        )
    if horizon > 10000:
        raise MCPToolError(
            f"horizon={horizon} is too large",
            "Maximum supported horizon is 10000",
            "Reduce horizon or call generate_forecast in batches",
        )

    # Guard: interval_alpha must be a valid fraction when intervals are
    # requested. WorkflowFit.forecast() converts this to conf_level =
    # 1 - interval_alpha and raises ValueError if that isn't in (0, 1)
    # exclusive -- validate here first so a bad value gets a clear,
    # actionable error instead of that ValueError being swallowed later.
    if include_intervals:
        if (
            not isinstance(interval_alpha, (int, float))
            or isinstance(interval_alpha, bool)
            or not (0.0 < interval_alpha < 1.0)
        ):
            raise MCPToolError(
                f"Invalid interval_alpha={interval_alpha!r}",
                "interval_alpha must be a fraction in (0, 1) exclusive, since it is "
                "converted to conf_level = 1 - interval_alpha for the underlying "
                "forecast() call, which itself requires conf_level in (0, 1) exclusive",
                "Use a fraction like 0.05 for 95% intervals, not a percentage "
                "(e.g. 5) or an out-of-range value",
            )

    # Check if the fitted object supports forecast()
    if not hasattr(wf_fit, "forecast"):
        raise MCPToolError(
            "This model does not support forecast()",
            "forecast() is only available for time series WorkflowFit objects",
            "Use the predict tool with new data instead, or fit a time series model "
            "(e.g., arima_reg, prophet_reg, exp_smoothing)",
        )

    # Resolve exogenous data
    new_data = None
    if new_data_id and new_data_id.strip():
        new_data = ctx.lifespan_context.datasets.get(new_data_id)

    # Generate forecast
    try:
        kwargs = {"horizon": horizon}
        if new_data is not None:
            kwargs["new_data"] = new_data
        forecast_df = wf_fit.forecast(**kwargs)
    except Exception as exc:
        raise MCPToolError(
            "Forecast generation failed",
            str(exc),
            "Ensure the model is a fitted time series workflow. "
            "forecast() requires a time series engine (arima_reg, prophet_reg, etc.)",
        ) from exc

    # Optionally add prediction intervals
    # Note: conformal_predict requires observed outcomes for calibration,
    # which forecast data (future dates) does not have. Instead, use the
    # forecast method's own conf_level parameter when the engine supports it.
    intervals_note = None
    if include_intervals:
        if ".pred_lower" not in forecast_df.columns:
            try:
                interval_forecast = wf_fit.forecast(
                    horizon=horizon,
                    conf_level=1.0 - interval_alpha,
                    **({"new_data": new_data} if new_data is not None else {}),
                )
                if ".pred_lower" in interval_forecast.columns:
                    forecast_df[".pred_lower"] = interval_forecast[".pred_lower"].values
                    forecast_df[".pred_upper"] = interval_forecast[".pred_upper"].values
                else:
                    intervals_note = (
                        "**Note**: `include_intervals=True` was requested, but this "
                        "engine did not produce `.pred_lower`/`.pred_upper` columns -- "
                        "only point forecasts are shown below."
                    )
            except ValueError:
                # forecast()'s own deliberate input validation (e.g. an
                # out-of-range conf_level) -- a real, actionable error, not an
                # "unsupported engine" signal. Surface it instead of swallowing it.
                raise
            except Exception as exc:
                logger.debug(
                    "Engine does not support prediction intervals via conf_level",
                    exc_info=True,
                )
                intervals_note = (
                    "**Note**: `include_intervals=True` was requested, but computing "
                    f"prediction intervals failed for this engine ({exc}) -- only "
                    "point forecasts are shown below."
                )

    parts = [
        f"### Forecast",
        f"**Model**: `{model_id}`",
        f"**Horizon**: {horizon} steps ({frequency} frequency)",
        f"**Rows**: {len(forecast_df)}",
    ]
    if intervals_note:
        parts.append(intervals_note)
    parts += [
        "",
        dataframe_to_markdown(forecast_df, max_rows=60, title="Forecast Results"),
    ]
    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def set_model_engine(
    ctx: Context,
    model_id: str,
    engine: str,
    engine_args: dict | None = None,
) -> str:
    """Change the engine of a fitted model's specification.

    Creates a new model specification with a different engine backend.
    The original model remains unchanged (ModelSpec is immutable).
    This is useful when you want to refit a model with a different engine
    (e.g., switch from sklearn to xgboost for boost_tree).

    Note: This creates a new spec only -- you still need to fit the model
    with build_and_fit_workflow or fit_workflow.

    Parameters
    ----------
    model_id : str
        ID of a fitted model (from build_and_fit_workflow or fit_workflow).
    engine : str
        New engine name (e.g., "xgboost", "lightgbm", "sklearn").
    engine_args : dict, optional
        Additional engine-specific arguments.

    Returns
    -------
    str
        Markdown showing the old and new model specifications.
    """
    # Retrieve the fitted workflow
    wf_fit = ctx.lifespan_context.models.get(model_id)

    # Extract the ModelSpec from the fitted workflow
    old_spec = None
    if hasattr(wf_fit, "workflow") and hasattr(wf_fit.workflow, "spec"):
        old_spec = wf_fit.workflow.spec
    elif hasattr(wf_fit, "spec"):
        old_spec = wf_fit.spec

    if old_spec is None:
        raise MCPToolError(
            f"Cannot extract ModelSpec from model '{model_id}'",
            "The fitted object does not have a recognizable spec attribute",
            "This tool works with models fitted via build_and_fit_workflow",
        )

    old_engine = old_spec.engine
    old_model_type = old_spec.model_type
    old_args = dict(old_spec.args) if old_spec.args else {}

    # Validate the new engine is registered for this model type
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    valid_engines = sorted(eng for (mt, eng) in ENGINE_REGISTRY if mt == old_model_type)

    if not valid_engines:
        raise MCPToolError(
            f"No engines registered for model type '{old_model_type}'",
            "This model type may require optional dependencies",
            "Use list_engines to see all registered engines",
        )

    if engine not in valid_engines:
        raise MCPToolError(
            f"Invalid engine '{engine}' for model type '{old_model_type}'",
            f"Valid engines: {', '.join(valid_engines)}",
            "Use get_available_engines to see engine details and parameters",
        )

    # Create the new spec using set_engine (immutable operation)
    try:
        new_spec = old_spec.set_engine(engine, **(engine_args or {}))
    except Exception as exc:
        raise MCPToolError(
            f"Failed to set engine '{engine}' on {old_model_type}",
            str(exc),
            "Check that engine_args are valid for this engine. Use get_available_engines for details",
        ) from exc

    new_args = dict(new_spec.args) if new_spec.args else {}

    # Format response
    parts = [
        "### Engine Changed (New Spec Created)",
        "",
        f"**Model type:** `{old_model_type}`",
        f"**Model ID:** `{model_id}`",
        "",
        "| | Old | New |",
        "|---|-----|-----|",
        f"| **Engine** | `{old_engine}` | `{engine}` |",
        f"| **Args** | `{old_args}` | `{new_args}` |",
        "",
        "**Note:** This shows a comparison only. The original model is unchanged.",
        "To fit with the new engine, use `build_and_fit_workflow` with:",
        "",
        "```python",
        f'model_type="{old_model_type}", engine="{engine}"',
    ]
    if engine_args:
        parts.append(f"model_params={engine_args}")
    parts.append("```")

    return "\n".join(parts)


@mcp.tool()
@handle_tool_error
def export_workflow_sql(
    ctx: Context,
    model_id: str,
    table: str = "input",
    dialect: str = "sqlite",
) -> str:
    """Return a SQL scoring query for a fitted workflow.

    Supports ``linear_reg``, gaussian-identity, binomial-logit, and poisson-log
    ``glm``, and sklearn ``decision_tree``. Steps: ``step_normalize``,
    ``step_center``, ``step_scale``, ``step_impute_mean``,
    ``step_impute_median``, ``step_impute_mode``, ``step_dummy``, ``step_log``,
    ``step_sqrt``, ``step_poly``, ``step_interact``, ``step_other``, and
    arithmetic ``step_mutate``. Other steps and models raise an error that
    names the first unsupported one.

    Parameters
    ----------
    model_id : str
        ID of a fitted workflow from ``build_and_fit_workflow``.
    table : str
        Table name the ``SELECT`` reads from.
    dialect : str
        ``sqlite``, ``ansi``, ``postgres``, or ``duckdb``.
    """
    from py_workflows.export import to_sql

    try:
        wf_fit = ctx.lifespan_context.models.get(model_id)
    except KeyError as exc:
        raise MCPToolError(
            "Fitted workflow not found",
            str(exc),
            "Call build_and_fit_workflow first, then pass its model_id",
        ) from exc
    try:
        sql = to_sql(wf_fit, table=table, dialect=dialect)
    except NotImplementedError as exc:
        raise MCPToolError(
            "This workflow cannot be scored in SQL",
            str(exc),
            "Use a supported model and only the recipe steps named in this tool",
        ) from exc
    return sql
