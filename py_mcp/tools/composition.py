"""
Atomic workflow composition tools - build workflows step-by-step.
"""

import hashlib
import importlib
import logging
import time
from typing import Optional

import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_max_rows, dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec

logger = logging.getLogger("py_mcp.tools.composition")


def _import_model_func(model_type: str):
    """Import and return a model specification function by name."""
    try:
        mod = importlib.import_module(f"py_parsnip.models.{model_type}")
    except ModuleNotFoundError:
        raise MCPToolError(
            f"Unknown model_type '{model_type}'",
            f"No module py_parsnip.models.{model_type} exists",
            "Use list_models to see available model types",
        )
    func = getattr(mod, model_type, None)
    if func is None:
        raise MCPToolError(
            f"Module py_parsnip.models.{model_type} has no function '{model_type}'",
            "The module exists but does not export the expected factory function",
            "Check the model name spelling. Use list_models to see available model types",
        )
    return func


def _gen_workflow_id(prefix: str = "wf") -> str:
    """Generate a unique workflow ID."""
    ts = time.strftime("%H%M%S")
    h = hashlib.md5(f"{prefix}_{time.time()}".encode()).hexdigest()[:4]
    return f"{prefix}_{h}_{ts}"


# ===========================================================================
# create_workflow
# ===========================================================================


@mcp.tool()
@handle_tool_error
def create_workflow(ctx: Context) -> str:
    """Create an empty workflow for step-by-step composition.

    Use add_formula or add_recipe to set preprocessing, then add_model
    to set the model, then fit_workflow to train.

    Returns
    -------
    str
        workflow_id to use with subsequent composition tools.
    """
    from py_workflows.workflow import Workflow

    wf = Workflow()
    wf_id = _gen_workflow_id()
    ctx.lifespan_context.workflows[wf_id] = {
        "workflow": wf,
        "has_formula": False,
        "has_model": False,
    }

    return (
        f"### Workflow Created\n"
        f"- **workflow_id**: `{wf_id}`\n"
        f"- **Status**: Empty\n\n"
        f"Next steps:\n"
        f"1. Add preprocessing: `add_formula` or `add_recipe`\n"
        f"2. Add model: `add_model`\n"
        f"3. Train: `fit_workflow`"
    )


# ===========================================================================
# add_formula
# ===========================================================================


@mcp.tool()
@handle_tool_error
def add_formula(ctx: Context, workflow_id: str, formula: str) -> str:
    """Add an R-style formula to a workflow.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".

    Returns
    -------
    str
        Updated workflow status.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    if entry.get("has_recipe"):
        raise MCPToolError(
            "Workflow already has a recipe",
            "A workflow can have either a formula or a recipe, not both",
            "Create a new workflow to use a formula instead",
        )

    try:
        entry["workflow"] = entry["workflow"].add_formula(formula)
        entry["has_formula"] = True
        entry["formula"] = formula
    except Exception as exc:
        raise MCPToolError(
            f"Invalid formula: {exc}",
            "Formula must be in R-style format with outcome ~ predictors",
            "Example: 'y ~ x1 + x2' or 'y ~ .' for all predictors",
        ) from exc

    return (
        f"### Formula Added\n"
        f"- **workflow_id**: `{workflow_id}`\n"
        f"- **Formula**: `{formula}`\n"
        f"- **Next step**: Add a model with `add_model`"
    )


# ===========================================================================
# add_recipe
# ===========================================================================


@mcp.tool()
@handle_tool_error
def add_recipe(
    ctx: Context,
    workflow_id: str,
    formula: str,
    steps: list[dict],
) -> str:
    """Add a recipe (formula + preprocessing steps) to a workflow.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    formula : str
        R-style formula for the recipe, e.g. "y ~ x1 + x2".
    steps : list[dict]
        Preprocessing steps to apply. Each dict has:
        - "step": step name (e.g. "step_normalize", "step_lag")
        - "columns": column names or selector (e.g. ["x1", "x2"])
        - "params": optional dict of step parameters

    Returns
    -------
    str
        Updated workflow status with step summary.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    if entry.get("has_formula"):
        raise MCPToolError(
            "Workflow already has a formula",
            "A workflow can have either a formula or a recipe, not both",
            "Create a new workflow to use a recipe instead",
        )

    from py_recipes.recipe import Recipe

    # Resolve template DataFrame from any registered dataset
    # (steps need column metadata for prep/bake)
    template_df = None
    all_datasets = ctx.lifespan_context.datasets.list_datasets()
    if all_datasets:
        try:
            template_df = ctx.lifespan_context.datasets.get(all_datasets[0]["dataset_id"])
        except KeyError:
            pass

    if template_df is not None:
        rec = Recipe(formula, template_df)
    else:
        rec = Recipe(formula=formula)
    applied_steps = []

    for step_def in steps:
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
                "No recipe method with this name exists",
                "Use list_recipe_steps to see available steps and their parameters",
            )
        try:
            rec = step_method(columns, **params)
            applied_steps.append(step_name)
        except Exception as exc:
            raise MCPToolError(
                f"Failed to add step '{step_name}': {exc}",
                "The step could not be applied with the given columns and parameters",
                "Check step parameters are correct. Use list_recipe_steps for parameter details",
            ) from exc

    try:
        entry["workflow"] = entry["workflow"].add_recipe(rec)
        entry["has_recipe"] = True
        entry["formula"] = formula
        entry["recipe_steps"] = applied_steps
    except Exception as exc:
        raise MCPToolError(
            f"Failed to add recipe to workflow: {exc}",
            "The recipe could not be attached to the workflow",
            "Check that the formula and steps are valid",
        ) from exc

    step_list = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(applied_steps))
    return (
        f"### Recipe Added\n"
        f"- **workflow_id**: `{workflow_id}`\n"
        f"- **Formula**: `{formula}`\n"
        f"- **Steps** ({len(applied_steps)}):\n{step_list}\n"
        f"- **Next step**: Add a model with `add_model`"
    )


# ===========================================================================
# add_model
# ===========================================================================


@mcp.tool()
@handle_tool_error
def add_model(
    ctx: Context,
    workflow_id: str,
    model_type: str,
    engine: str,
    model_params: Optional[dict] = None,
    mode: Optional[str] = None,
    quantile_levels: Optional[str] = None,
) -> str:
    """Add a model specification to a workflow.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    model_type : str
        Model type, e.g. "linear_reg", "boost_tree", "rand_forest".
    engine : str
        Engine backend, e.g. "sklearn", "xgboost".
    model_params : dict, optional
        Hyperparameters, e.g. {"trees": 100, "tree_depth": 5}.
        ``mode`` and ``quantile_levels`` placed here are applied with
        ``set_mode`` and are not passed to the factory.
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
        Updated workflow status.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    model_func = _import_model_func(model_type)
    stored = dict(model_params or {})
    if mode not in (None, ""):
        stored["mode"] = mode
    if quantile_levels not in (None, ""):
        stored["quantile_levels"] = quantile_levels
    try:
        spec = build_model_spec(model_func, engine, stored)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create model spec: {exc}",
            f"Could not create {model_type} with engine={engine} and params={model_params}",
            "Use list_models and list_engines to see valid model types, engines, and parameters. "
            "Quantile regression needs mode='quantile regression' and quantile_levels.",
        ) from exc

    try:
        entry["workflow"] = entry["workflow"].add_model(spec)
        entry["has_model"] = True
        entry["model_type"] = model_type
        entry["engine"] = engine
        entry["model_params"] = stored
    except Exception as exc:
        raise MCPToolError(
            f"Failed to add model to workflow: {exc}",
            "The model spec could not be attached to the workflow",
            "Check that the model type and engine are compatible",
        ) from exc

    has_preproc = entry.get("has_formula") or entry.get("has_recipe")
    next_step = (
        "Train with `fit_workflow`"
        if has_preproc
        else "Add preprocessing with `add_formula` or `add_recipe`"
    )

    return (
        f"### Model Added\n"
        f"- **workflow_id**: `{workflow_id}`\n"
        f"- **Model**: {model_type} ({engine})\n"
        f"- **Params**: {model_params or 'defaults'}\n"
        f"- **Next step**: {next_step}"
    )


def _mcp_class_label(value: Optional[str]) -> object:
    """Keep integer-looking labels as ints so they match a 0/1 outcome."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if number.is_integer():
        return int(number)
    return number


# ===========================================================================
# add_postprocessor
# ===========================================================================


@mcp.tool()
@handle_tool_error
def add_postprocessor(
    ctx: Context,
    workflow_id: str,
    clip_lower: Optional[float] = None,
    clip_upper: Optional[float] = None,
    round_digits: Optional[int] = None,
    threshold: Optional[float] = None,
    positive_class: str = "1",
    negative_class: str = "0",
    calibrate: str = "",
    calibration_prop: Optional[float] = None,
    buffer: Optional[float] = None,
) -> str:
    """Clip, round, threshold, or calibrate a workflow's predictions.

    Calibration is fit at ``fit_workflow`` time on ``calibration_prop`` (the
    time-ordered tail) or on a calibration frame passed to ``Workflow.fit``.
    ``buffer`` marks an equivocal band around ``threshold``.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    clip_lower, clip_upper : float, optional
        Bounds for numeric prediction columns. Omit a bound to leave that
        side open. Pass at least one to clip.
    round_digits : int, optional
        Decimal places. This is the ``round`` argument of
        ``Workflow.add_postprocessor``.
    threshold : float, optional
        Writes ``.pred_class`` from ``.pred`` (or from the positive class
        probability) using this cutoff.
    positive_class, negative_class : str
        Labels for the threshold. Integer-looking values are stored as ints.
    calibrate : str
        ``logistic``, ``isotonic``, ``beta``, or ``linear``. Empty leaves
        calibration off.
    calibration_prop : float, optional
        Time-ordered tail fraction used only to fit the calibrator.
    buffer : float, optional
        Half-width of the equivocal zone around ``threshold``.

    Returns
    -------
    str
        Updated workflow status.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None or "workflow" not in entry:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    clip = None
    if clip_lower is not None or clip_upper is not None:
        clip = (clip_lower, clip_upper)

    try:
        entry["workflow"] = entry["workflow"].add_postprocessor(
            clip=clip,
            round=round_digits,
            threshold=threshold,
            positive_class=_mcp_class_label(positive_class),
            negative_class=_mcp_class_label(negative_class),
            calibrate=calibrate or None,
            calibration_prop=calibration_prop,
            buffer=buffer,
        )
    except ValueError as exc:
        raise MCPToolError(
            f"Failed to add postprocessor: {exc}",
            "clip, round_digits, threshold, calibrate, or buffer was missing or invalid",
            "Pass clip bounds, round_digits, threshold, or calibrate "
            "(logistic, isotonic, beta, linear) with calibration_prop",
        ) from exc

    return (
        f"### Postprocessor Added\n"
        f"- **workflow_id**: `{workflow_id}`\n"
        f"- **Adjustments**: {entry['workflow'].post.describe()}\n"
        f"- **Next step**: Train with `fit_workflow` after a preprocessor and a model are set"
    )


# ===========================================================================
# add_step
# ===========================================================================


@mcp.tool()
@handle_tool_error
def add_step(
    ctx: Context,
    workflow_id: str,
    step_name: str,
    columns: Optional[list[str]] = None,
    params: Optional[dict] = None,
) -> str:
    """Add a preprocessing step to a workflow's recipe.

    The workflow must already have a recipe (from add_recipe).

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    step_name : str
        Step name, e.g. "step_normalize", "step_lag", "step_dummy".
    columns : list[str], optional
        Columns to apply the step to. If None, applies to all applicable.
    params : dict, optional
        Step parameters, e.g. {"lags": [1, 7, 14]}.

    Returns
    -------
    str
        Updated step list.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    if not entry.get("has_recipe"):
        raise MCPToolError(
            "Workflow has no recipe to add steps to",
            "Steps can only be added to workflows that already have a recipe",
            "Use add_recipe first to create a recipe, then add_step for additional steps",
        )

    # Get the current recipe from the workflow's preprocessor attribute
    wf = entry["workflow"]
    rec = getattr(wf, "preprocessor", None)
    if rec is None or isinstance(rec, str):
        raise MCPToolError(
            "Cannot access workflow recipe",
            "The workflow's internal recipe is not accessible for step addition",
            "Use add_recipe with all steps at once instead",
        )

    step_method = getattr(rec, step_name, None)
    if step_method is None:
        raise MCPToolError(
            f"Unknown recipe step '{step_name}'",
            "No recipe method with this name exists",
            "Use list_recipe_steps to see available steps and their parameters",
        )

    try:
        # H-1: omitted/empty columns must be None so the step's default
        # selector (all_numeric_predictors + univariate fallback) applies.
        # An explicit [] resolves to zero columns -> silent no-op step.
        rec = step_method(columns or None, **(params or {}))
        entry["recipe_steps"] = entry.get("recipe_steps", []) + [step_name]
    except Exception as exc:
        raise MCPToolError(
            f"Failed to add step '{step_name}': {exc}",
            "The step could not be applied with the given columns and parameters",
            "Check step parameters. Use list_recipe_steps for parameter details",
        ) from exc

    # Rebuild workflow with updated recipe
    from py_workflows.workflow import Workflow

    new_wf = Workflow().add_recipe(rec)
    if entry.get("has_model"):
        model_func = _import_model_func(entry["model_type"])
        spec = build_model_spec(model_func, entry["engine"], entry.get("model_params") or {})
        new_wf = new_wf.add_model(spec)

    entry["workflow"] = new_wf

    steps = entry.get("recipe_steps", [])
    step_list = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
    return (
        f"### Step Added\n"
        f"- **workflow_id**: `{workflow_id}`\n"
        f"- **New step**: {step_name}\n"
        f"- **All steps** ({len(steps)}):\n{step_list}"
    )


# ===========================================================================
# fit_workflow
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_workflow(
    ctx: Context,
    workflow_id: str,
    dataset_id: str,
    test_prop: float = 0.2,
) -> str:
    """Fit a composed workflow on a dataset.

    Requires a workflow with both preprocessing (formula/recipe) and model
    already added via create_workflow → add_formula/add_recipe → add_model.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow.
    dataset_id : str
        ID of a dataset from load_dataset.
    test_prop : float
        Proportion of data for testing (default 0.2).

    Returns
    -------
    str
        model_id of the fitted model, plus metrics summary.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    if not (entry.get("has_formula") or entry.get("has_recipe")):
        raise MCPToolError(
            "Workflow has no preprocessing",
            "A workflow must have either a formula or a recipe before fitting",
            "Add a formula with add_formula or a recipe with add_recipe before fitting",
        )

    if not entry.get("has_model"):
        raise MCPToolError(
            "Workflow has no model",
            "A workflow must have a model specification before fitting",
            "Add a model with add_model before fitting",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Guard: test_prop bounds
    if not (0.0 < test_prop < 1.0):
        raise MCPToolError(
            f"Invalid test_prop={test_prop}",
            "test_prop must be strictly between 0.0 and 1.0 (exclusive)",
            "Common values: 0.2 (80/20 split), 0.3 (70/30 split)",
        )

    # Guard: minimum rows
    if len(data) < 10:
        raise MCPToolError(
            f"Dataset too small for fitting ({len(data)} rows)",
            "fit_workflow requires at least 10 rows",
            "Load a larger dataset",
        )

    wf = entry["workflow"]

    # Split data
    from py_rsample.initial_split import initial_time_split

    # Auto-detect date column for chronological splitting
    date_column = None
    for col in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[col]):
            date_column = col
            break

    split = initial_time_split(data, prop=1 - test_prop, date_column=date_column)
    train_data = split.training()
    test_data = split.testing()

    # Fit
    try:
        wf_fit = wf.fit(train_data)
    except Exception as exc:
        raise MCPToolError(
            f"Workflow fitting failed: {exc}",
            "The model could not be trained on the provided data",
            "Check that formula/recipe, model, and data are all compatible. "
            "Use explore_dataset to verify column names match the formula",
        ) from exc

    # Register the fitted model
    model_type = entry.get("model_type", "unknown")
    engine = entry.get("engine", "unknown")
    formula = entry.get("formula", "")

    metadata = {
        "formula": formula,
        "dataset_id": dataset_id,
        "workflow_id": workflow_id,
        "test_prop": test_prop,
    }
    model_id = ctx.lifespan_context.models.register(
        fitted_object=wf_fit,
        model_type=model_type,
        engine=engine,
        metadata=metadata,
    )

    # Compute test metrics
    parts = [
        f"### Workflow Fitted Successfully",
        f"- **model_id**: `{model_id}`",
        f"- **workflow_id**: `{workflow_id}`",
        f"- **Model**: {model_type} ({engine})",
        f"- **Formula**: `{formula}`",
        f"- **Train rows**: {len(train_data)} | **Test rows**: {len(test_data)}",
    ]

    try:
        preds = wf_fit.predict(test_data)
        outcome_col = formula.split("~")[0].strip()
        if outcome_col in test_data.columns and ".pred" in preds.columns:
            import numpy as np

            truth = test_data[outcome_col].values[-len(preds) :]
            pred_vals = preds[".pred"].values
            min_len = min(len(truth), len(pred_vals))
            truth = truth[-min_len:]
            pred_vals = pred_vals[-min_len:]
            residuals = truth - pred_vals
            rmse_val = float(np.sqrt(np.mean(residuals**2)))
            mae_val = float(np.mean(np.abs(residuals)))
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((truth - np.mean(truth)) ** 2)
            r2_val = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

            parts.extend(
                [
                    "",
                    "**Test Metrics**:",
                    f"- RMSE: {rmse_val:.4f}",
                    f"- MAE: {mae_val:.4f}",
                    f"- R²: {r2_val:.4f}",
                ]
            )
    except Exception:
        logger.debug("Error computing test metrics in fit_workflow", exc_info=True)

    return "\n".join(parts)


# ===========================================================================
# bake_preview
# ===========================================================================


@mcp.tool()
@handle_tool_error
def bake_preview(
    ctx: Context,
    workflow_id: str,
    dataset_id: str,
    n_rows: int = 10,
) -> str:
    """Preview the result of applying a workflow's recipe to data.

    Shows what the preprocessed data looks like before model fitting.
    Useful for verifying that recipe steps produce expected results.

    Parameters
    ----------
    workflow_id : str
        ID from create_workflow (must have a recipe added).
    dataset_id : str
        ID of a dataset to preview.
    n_rows : int
        Number of rows to show (default 10).

    Returns
    -------
    str
        Markdown table of preprocessed data preview.
    """
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is None:
        raise MCPToolError(
            f"Workflow '{workflow_id}' not found",
            "No workflow with this ID exists in the registry",
            "Use create_workflow to create a new workflow, or list_workflows to see existing IDs",
        )

    if not entry.get("has_recipe"):
        raise MCPToolError(
            "Workflow has no recipe for preview",
            "Use add_recipe to add preprocessing steps first",
            "For formula-only workflows, use explore_dataset to see the data",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Get and prep the recipe from the workflow's preprocessor attribute
    wf = entry["workflow"]
    rec = getattr(wf, "preprocessor", None)
    if rec is None or isinstance(rec, str):
        raise MCPToolError(
            "Could not access workflow recipe",
            "The workflow's internal recipe is not accessible",
            "Use add_recipe with all steps at once instead of bake_preview",
        )

    try:
        prepped = rec.prep(data)
        baked = prepped.bake(data)
    except Exception as exc:
        raise MCPToolError(
            f"Recipe preprocessing failed: {exc}",
            "The recipe could not be prepped or baked on the provided data",
            "Check that recipe steps are compatible with the data columns and types",
        ) from exc

    parts = [
        f"### Bake Preview",
        f"- **workflow_id**: `{workflow_id}`",
        f"- **Original shape**: {data.shape[0]} rows x {data.shape[1]} columns",
        f"- **Baked shape**: {baked.shape[0]} rows x {baked.shape[1]} columns",
        "",
    ]

    # Show column changes
    orig_cols = set(data.columns)
    baked_cols = set(baked.columns)
    added = baked_cols - orig_cols
    removed = orig_cols - baked_cols
    if added:
        parts.append(f"**Columns added**: {sorted(added)}")
    if removed:
        parts.append(f"**Columns removed**: {sorted(removed)}")
    parts.append("")

    parts.append(dataframe_to_markdown(baked, max_rows=n_rows, title="Preview"))
    return "\n".join(parts)


# ===========================================================================
# list_selectors
# ===========================================================================


@mcp.tool()
@handle_tool_error
def list_selectors(ctx: Context) -> str:
    """List available column selector functions for recipe steps.

    Selectors help target specific columns in recipe steps without
    naming them explicitly. They are context-aware (e.g., automatically
    exclude the outcome column).

    Returns
    -------
    str
        Markdown table of available selectors with descriptions.
    """
    selectors = [
        ("all_predictors()", "All predictor columns (excludes outcome)"),
        ("all_outcomes()", "The outcome/target column"),
        ("all_numeric_predictors()", "Numeric predictor columns only"),
        ("all_nominal_predictors()", "Categorical/string predictor columns only"),
        ("all_numeric()", "All numeric columns (int + float)"),
        ("all_nominal()", "All object/category columns"),
        ("all_integer()", "All integer columns"),
        ("all_float()", "All float columns"),
        ("all_string()", "All string/object columns"),
        ("all_datetime()", "All datetime columns"),
        ("starts_with('prefix')", "Columns starting with prefix"),
        ("ends_with('suffix')", "Columns ending with suffix"),
        ("has_role('role')", "Columns with a specific role"),
    ]

    rows = [{"selector": s, "description": d} for s, d in selectors]
    df = pd.DataFrame(rows)

    parts = [
        "### Available Column Selectors",
        "",
        "Selectors can be used in recipe step `columns` parameter to dynamically",
        "select columns based on type or role. They are context-aware and",
        "automatically exclude the outcome column when used within a recipe.",
        "",
        dataframe_to_markdown(df, title="Selectors"),
        "",
        '**Usage example**: `{"step": "step_normalize", "columns": ["all_numeric_predictors()"]}`',
    ]
    return "\n".join(parts)


# ===========================================================================
# list_workflows
# ===========================================================================


@mcp.tool()
@handle_tool_error
def list_workflows(ctx: Context) -> str:
    """List all workflows currently in the workflow registry.

    Shows unfitted workflows created with create_workflow, along with
    their current composition status (formula/recipe, model).

    Returns
    -------
    str
        Summary of all workflows.
    """
    workflows = ctx.lifespan_context.workflows
    if not workflows:
        return "No workflows in registry. Use `create_workflow` to create one."

    rows = []
    for wf_id, entry in workflows.items():
        if isinstance(entry, dict) and "workflow" in entry:
            preproc = (
                "recipe"
                if entry.get("has_recipe")
                else ("formula" if entry.get("has_formula") else "none")
            )
            model = entry.get("model_type", "none")
            formula = entry.get("formula", "")
            rows.append(
                {
                    "workflow_id": wf_id,
                    "preprocessing": preproc,
                    "model": model,
                    "formula": formula[:40],
                    "ready_to_fit": "yes" if (preproc != "none" and model != "none") else "no",
                }
            )

    if not rows:
        return "No composition workflows found. WorkflowSet entries are listed separately."

    df = pd.DataFrame(rows)
    return dataframe_to_markdown(df, title="Workflows")


# ===========================================================================
# extract_preprocessed_data
# ===========================================================================


@mcp.tool()
@handle_tool_error
def extract_preprocessed_data(
    ctx: Context,
    workflow_id: str,
    dataset_id: str = "",
    max_rows: int = 20,
) -> str:
    """Extract the preprocessed data that a fitted model actually sees.

    After fitting a workflow, this tool shows the transformed features
    (after formula expansion or recipe baking) that the model uses for
    training or prediction. Useful for debugging and understanding
    preprocessing pipelines.

    Parameters
    ----------
    workflow_id : str
        ID of a fitted model (from fit_workflow or build_and_fit_workflow).
        Looked up in the model registry first, then the workflow registry.
    dataset_id : str, optional
        Dataset to preprocess. If empty, attempts to use the training data
        associated with the model.
    max_rows : int
        Maximum rows to display in the preview table (default 20).

    Returns
    -------
    str
        Markdown with shape, column names with dtypes, and a data preview.
    """
    check_max_rows(max_rows)
    # Try model registry first, then workflow registry
    wf_fit = None
    source = None

    try:
        wf_fit = ctx.lifespan_context.models.get(workflow_id)
        source = "model_registry"
    except KeyError:
        pass

    if wf_fit is None:
        entry = ctx.lifespan_context.workflows.get(workflow_id, None)
        if entry is not None and isinstance(entry, dict):
            # Could be a fitted workflow stored directly
            wf_fit = entry.get("fitted_workflow") or entry.get("workflow")
            source = "workflow_registry"

    if wf_fit is None:
        raise MCPToolError(
            f"No fitted workflow found for '{workflow_id}'",
            "The ID was not found in the model or workflow registries",
            "Use fit_workflow to fit a workflow first, or list_registered_models to see available IDs",
        )

    # Check that the object has extract_preprocessed_data
    if not hasattr(wf_fit, "extract_preprocessed_data"):
        raise MCPToolError(
            f"Object '{workflow_id}' does not support extract_preprocessed_data",
            f"Found object of type {type(wf_fit).__name__} which has no preprocessing extraction",
            "This tool requires a fitted WorkflowFit object",
        )

    # Get the data to preprocess
    if dataset_id:
        data = ctx.lifespan_context.datasets.get(dataset_id)
    else:
        raise MCPToolError(
            "dataset_id is required",
            "Provide the dataset_id of the data to preprocess",
            "Use list_registered_datasets to see available datasets",
        )

    # Extract preprocessed data
    try:
        preprocessed = wf_fit.extract_preprocessed_data(data)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to extract preprocessed data: {exc}",
            "The preprocessing pipeline could not be applied to the given data",
            "Ensure the data has the same columns as the training data",
        ) from exc

    # Build response
    parts = [
        "### Preprocessed Data",
        "",
        f"**Source**: {source} (`{workflow_id}`)",
        f"**Input shape**: {data.shape[0]} rows x {data.shape[1]} columns",
        f"**Preprocessed shape**: {preprocessed.shape[0]} rows x {preprocessed.shape[1]} columns",
        "",
        "**Columns and dtypes**:",
    ]
    for col in preprocessed.columns:
        parts.append(f"- `{col}`: {preprocessed[col].dtype}")

    parts.append("")
    parts.append(dataframe_to_markdown(preprocessed, max_rows=max_rows, title="Preview"))

    return "\n".join(parts)


# ===========================================================================
# inspect_workflow
# ===========================================================================


@mcp.tool()
@handle_tool_error
def inspect_workflow(ctx: Context, workflow_id: str) -> str:
    """Inspect a workflow's structure and components.

    Shows the preprocessor (formula or recipe with steps), model specification
    (type, engine, mode, hyperparameters), and current status (unfitted/fitted).

    Parameters
    ----------
    workflow_id : str
        ID of a workflow from create_workflow, or a model ID from build_and_fit_workflow.

    Returns
    -------
    str
        Formatted markdown showing workflow structure.
    """
    # Check workflow registry first
    entry = ctx.lifespan_context.workflows.get(workflow_id)
    if entry is not None and isinstance(entry, dict):
        # Case 1: WorkflowSet entry
        if entry.get("type") == "workflowset":
            wf_set = entry.get("workflowset")
            n_wf = entry.get("n_workflows", "unknown")
            formulas = entry.get("formulas", [])
            model_specs = entry.get("model_specs", [])
            model_types = sorted({s.get("model_type", "?") for s in model_specs})

            parts = [
                "### Workflow Inspection",
                "",
                f"- **ID**: `{workflow_id}`",
                f"- **Type**: WorkflowSet",
                f"- **Workflow count**: {n_wf}",
                f"- **Formulas**: {len(formulas)}",
                f"- **Model types**: {', '.join(model_types)}",
            ]
            if formulas:
                parts.append("")
                parts.append("**Formulas**:")
                for i, f in enumerate(formulas, 1):
                    parts.append(f"  {i}. `{f}`")
            return "\n".join(parts)

        # Case 2: Prepped recipe entry
        if "prepped_recipe" in entry:
            formula = entry.get("formula", "unknown")
            step_names = entry.get("steps", [])
            parts = [
                "### Workflow Inspection",
                "",
                f"- **ID**: `{workflow_id}`",
                f"- **Type**: Prepped Recipe",
                f"- **Status**: Prepped",
                f"- **Formula**: `{formula}`",
                f"- **Steps** ({len(step_names)}): {', '.join(step_names) if step_names else 'none'}",
            ]
            return "\n".join(parts)

        # Case 3: Unfitted workflow entry (from create_workflow)
        if "workflow" in entry:
            has_formula = entry.get("has_formula", False)
            has_recipe = entry.get("has_recipe", False)
            has_model = entry.get("has_model", False)

            # Preprocessor info
            if has_recipe:
                preproc_type = "Recipe"
                recipe_steps = entry.get("recipe_steps", [])
                preproc_detail = (
                    f"{len(recipe_steps)} steps: {', '.join(recipe_steps)}"
                    if recipe_steps
                    else "no steps"
                )
            elif has_formula:
                preproc_type = "Formula"
                preproc_detail = entry.get("formula", "")
            else:
                preproc_type = "None"
                preproc_detail = "No preprocessor set"

            # Model info
            if has_model:
                model_type = entry.get("model_type", "unknown")
                engine = entry.get("engine", "unknown")
                model_detail = f"{model_type} ({engine})"
            else:
                model_detail = "No model set"

            parts = [
                "### Workflow Inspection",
                "",
                f"- **ID**: `{workflow_id}`",
                f"- **Status**: Unfitted",
                f"- **Preprocessor**: {preproc_type}",
            ]
            if preproc_type == "Formula":
                parts.append(f"  - Formula: `{preproc_detail}`")
            elif preproc_type == "Recipe":
                parts.append(f"  - {preproc_detail}")
                formula = entry.get("formula", "")
                if formula:
                    parts.append(f"  - Formula: `{formula}`")
            else:
                parts.append(f"  - {preproc_detail}")
            parts.append(f"- **Model**: {model_detail}")
            post = getattr(entry["workflow"], "post", None)
            if post is not None:
                parts.append(f"- **Postprocessor**: {post.describe()}")
            return "\n".join(parts)

    # Check model registry (fitted WorkflowFit)
    try:
        wf_fit = ctx.lifespan_context.models.get(workflow_id)
    except KeyError:
        wf_fit = None

    if wf_fit is not None:
        parts = [
            "### Workflow Inspection",
            "",
            f"- **ID**: `{workflow_id}`",
            f"- **Status**: Fitted",
        ]

        # Extract preprocessor info from the fitted workflow
        wf = getattr(wf_fit, "workflow", None)
        if wf is not None:
            preprocessor = getattr(wf, "preprocessor", None)
            if preprocessor is not None:
                if isinstance(preprocessor, str):
                    parts.append(f"- **Preprocessor**: Formula")
                    parts.append(f"  - Formula: `{preprocessor}`")
                else:
                    # It's a Recipe or PreparedRecipe object
                    preproc_name = type(preprocessor).__name__
                    parts.append(f"- **Preprocessor**: {preproc_name}")
                    if hasattr(preprocessor, "steps"):
                        step_names = []
                        for step in preprocessor.steps:
                            step_names.append(type(step).__name__)
                        if step_names:
                            parts.append(f"  - Steps: {', '.join(step_names)}")
            else:
                parts.append(f"- **Preprocessor**: None")

            spec = getattr(wf, "spec", None)
            if spec is not None:
                model_type = getattr(spec, "model_type", "unknown")
                engine = getattr(spec, "engine", "unknown")
                mode = getattr(spec, "mode", "unknown")
                args = getattr(spec, "args", {})
                parts.append(f"- **Model**: {model_type} ({engine})")
                parts.append(f"  - Mode: {mode}")
                if args:
                    parts.append(
                        f"  - Hyperparameters: {dict(args) if hasattr(args, 'items') else args}"
                    )
            else:
                parts.append(f"- **Model**: unknown")
        else:
            parts.append(f"- **Preprocessor**: unknown")
            parts.append(f"- **Model**: unknown")

        # Include metadata from model registry if available
        try:
            metadata = ctx.lifespan_context.models.get_metadata(workflow_id)
            if metadata:
                if "formula" in metadata and metadata["formula"]:
                    parts.append(f"- **Formula**: `{metadata['formula']}`")
                if "dataset_id" in metadata:
                    parts.append(f"- **Dataset**: `{metadata['dataset_id']}`")
        except (KeyError, AttributeError):
            pass

        return "\n".join(parts)

    raise MCPToolError(
        f"ID '{workflow_id}' not found",
        "No workflow, workflowset, prepped recipe, or fitted model with this ID",
        "Use list_workflows or list_registered_models to see available IDs",
    )


# ===========================================================================
# get_recipe_info
# ===========================================================================


@mcp.tool()
@handle_tool_error
def get_recipe_info(ctx: Context, recipe_id: str) -> str:
    """Get detailed information about a recipe's structure.

    Shows the formula, all preprocessing steps with their parameters,
    and column roles (predictors, outcomes, extras).

    Parameters
    ----------
    recipe_id : str
        ID of a recipe -- either a prepped recipe (from prep_recipe) or
        a workflow that has a recipe attached.

    Returns
    -------
    str
        Markdown with recipe details.
    """
    # Check workflow registry
    entry = ctx.lifespan_context.workflows.get(recipe_id)

    if entry is not None and isinstance(entry, dict):
        # Case 1: Prepped recipe entry
        if "prepped_recipe" in entry:
            prepped = entry["prepped_recipe"]
            formula = entry.get("formula", "unknown")
            step_names = entry.get("steps", [])

            parts = [
                "### Recipe Info",
                "",
                f"- **ID**: `{recipe_id}`",
                f"- **Type**: Prepped Recipe",
                f"- **Formula**: `{formula}`",
                f"- **Steps** ({len(step_names)}):",
            ]
            for i, sn in enumerate(step_names, 1):
                parts.append(f"  {i}. {sn}")

            # Try to extract detailed step info from the prepped recipe object
            if hasattr(prepped, "steps") and prepped.steps:
                parts.append("")
                parts.append("**Step Details**:")
                for step_obj in prepped.steps:
                    cls_name = type(step_obj).__name__
                    parts.append(f"- **{cls_name}**")
                    # Try to get column info
                    if hasattr(step_obj, "columns"):
                        cols = step_obj.columns
                        if cols:
                            parts.append(f"  - Columns: {cols}")

            # Try to extract column roles
            if hasattr(prepped, "var_info"):
                try:
                    var_info = prepped.var_info
                    if var_info is not None and hasattr(var_info, "items"):
                        parts.append("")
                        parts.append("**Column Roles**:")
                        for col, role in var_info.items():
                            parts.append(f"  - `{col}`: {role}")
                except Exception:
                    logger.debug("Error extracting column roles from recipe", exc_info=True)
            elif hasattr(prepped, "template"):
                try:
                    template = prepped.template
                    if template is not None and hasattr(template, "columns"):
                        parts.append("")
                        parts.append(f"**Template columns**: {list(template.columns)}")
                except Exception:
                    logger.debug("Error extracting template columns from recipe", exc_info=True)

            return "\n".join(parts)

        # Case 2: Workflow with recipe
        if "workflow" in entry and entry.get("has_recipe"):
            formula = entry.get("formula", "")
            recipe_steps = entry.get("recipe_steps", [])

            parts = [
                "### Recipe Info",
                "",
                f"- **ID**: `{recipe_id}`",
                f"- **Type**: Workflow Recipe (unfitted)",
                f"- **Formula**: `{formula}`",
                f"- **Steps** ({len(recipe_steps)}):",
            ]
            for i, sn in enumerate(recipe_steps, 1):
                parts.append(f"  {i}. {sn}")

            return "\n".join(parts)

        # Case 3: Workflow or other entry without recipe
        if "workflow" in entry and not entry.get("has_recipe"):
            raise MCPToolError(
                f"Workflow '{recipe_id}' has no recipe",
                "This workflow uses a formula, not a recipe",
                "Use inspect_workflow to see full workflow details, or create a recipe-based workflow",
            )

        # Case 4: WorkflowSet entry
        if entry.get("type") == "workflowset":
            raise MCPToolError(
                f"'{recipe_id}' is a WorkflowSet, not a recipe",
                "get_recipe_info is for individual recipe inspection",
                "Use inspect_workflow to see WorkflowSet details",
            )

    # Check model registry (fitted workflow with recipe)
    try:
        wf_fit = ctx.lifespan_context.models.get(recipe_id)
    except KeyError:
        wf_fit = None

    if wf_fit is not None:
        wf = getattr(wf_fit, "workflow", None)
        if wf is not None:
            preprocessor = getattr(wf, "preprocessor", None)
            if preprocessor is not None and not isinstance(preprocessor, str):
                preproc_name = type(preprocessor).__name__
                parts = [
                    "### Recipe Info",
                    "",
                    f"- **ID**: `{recipe_id}`",
                    f"- **Type**: {preproc_name} (from fitted model)",
                ]

                if hasattr(preprocessor, "steps") and preprocessor.steps:
                    parts.append(f"- **Steps** ({len(preprocessor.steps)}):")
                    for i, step_obj in enumerate(preprocessor.steps, 1):
                        cls_name = type(step_obj).__name__
                        parts.append(f"  {i}. {cls_name}")
                else:
                    parts.append("- **Steps**: none")

                return "\n".join(parts)
            else:
                raise MCPToolError(
                    f"Fitted model '{recipe_id}' does not use a recipe",
                    "The model uses a formula preprocessor, not a recipe",
                    "Use inspect_workflow to see the full model details",
                )

    raise MCPToolError(
        f"ID '{recipe_id}' not found",
        "No recipe, workflow, or fitted model with this ID",
        "Use list_workflows or list_registered_models to see available IDs",
    )
