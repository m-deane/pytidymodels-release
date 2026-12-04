"""
WorkflowSet tools - create, fit, and compare multiple workflows.
"""

import hashlib
import logging
import time
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import check_max_rows, dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec
from py_mcp.tools.modeling import _import_model_func

logger = logging.getLogger("py_mcp.tools.workflowsets")


def _gen_wfset_id() -> str:
    """Generate a unique workflow set ID."""
    ts = time.strftime("%H%M%S")
    h = hashlib.md5(f"wfset_{time.time()}".encode()).hexdigest()[:4]
    return f"wfset_{h}_{ts}"


# ===========================================================================
# create_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def create_workflowset(
    ctx: Context,
    formulas: list[str],
    model_specs: list[dict],
    recipe_steps: list[dict] | None = None,
) -> str:
    """Create a WorkflowSet from combinations of formulas and models.

    Use when comparing multiple models or formula variations. For a single
    model, use build_and_fit_workflow instead.

    Generates the Cartesian product of all formulas x all model specs,
    creating one workflow per combination. Use fit_workflowset to evaluate
    all combinations with cross-validation.

    Parameters
    ----------
    formulas : list[str]
        List of R-style formulas, e.g. ["y ~ x1 + x2", "y ~ x1"].
    model_specs : list[dict]
        List of model specifications. Each dict must have:
        - "model_type": str (e.g. "linear_reg", "boost_tree")
        - "engine": str (e.g. "sklearn", "xgboost")
        - "params": optional dict of hyperparameters. ``mode`` and
          ``quantile_levels`` in that dict are applied with ``set_mode``
          and are not factory arguments.
    recipe_steps : list[dict], optional
        Recipe preprocessing steps applied to all workflows.
        Each dict: {"step": "step_normalize", "columns": ["x1"], "params": {}}
        If provided, fit_workflowset_models will use recipes instead of plain formulas.

    Returns
    -------
    str
        workflowset_id and summary of all workflow combinations.
    """
    if not formulas:
        raise MCPToolError(
            "No formulas provided",
            "formulas must be a non-empty list of R-style formula strings",
            "Example: ['y ~ x1 + x2', 'y ~ .']",
        )
    if not model_specs:
        raise MCPToolError(
            "No model specs provided",
            "model_specs must be a non-empty list of model specification dicts",
            "Example: [{'model_type': 'linear_reg', 'engine': 'sklearn'}]",
        )

    for spec in model_specs:
        if "model_type" not in spec:
            raise MCPToolError(
                "Missing 'model_type' in model spec",
                f"Got: {spec}",
                "Each spec must have 'model_type' and 'engine'",
            )
        if "engine" not in spec:
            raise MCPToolError(
                "Missing 'engine' in model spec",
                f"Got: {spec}",
                "Each spec must have 'model_type' and 'engine'",
            )

    from py_workflowsets.workflowset import WorkflowSet

    # Build model specs using factory functions. A list, not a dict keyed by
    # f"{model_type}_{engine}" -- two specs sharing model_type+engine (e.g.
    # boost_tree/xgboost with different trees=) would otherwise collide on
    # that key and silently overwrite each other. WorkflowSet.from_cross()
    # already disambiguates duplicate model_types in list form.
    models = []
    for spec in model_specs:
        params = spec.get("params", {})
        model_type = spec["model_type"]
        engine = spec["engine"]
        name = f"{model_type}_{engine}"
        model_func = _import_model_func(model_type)
        try:
            ms = build_model_spec(model_func, engine, params, default_unknown=False)
            models.append(ms)
        except Exception as exc:
            raise MCPToolError(
                f"Failed to create model spec '{name}': {exc}",
                f"Could not create {model_type} with engine={engine} and params={params}",
                "Use list_models and list_engines to see valid model types, engines, and parameters",
            ) from exc

    # Build formula dict
    formula_dict = {}
    for i, f in enumerate(formulas):
        # Use a short name based on formula
        name = f"formula_{i+1}"
        formula_dict[name] = f

    # Create WorkflowSet from cross product
    try:
        wf_set = WorkflowSet.from_cross(
            formulas=list(formula_dict.values()),
            models=models,
        )
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create WorkflowSet: {exc}",
            "The cross product of formulas and models could not be created",
            "Check that all formulas are valid R-style format and model specs have correct types/engines",
        ) from exc

    # Store in workflows dict
    wfset_id = _gen_wfset_id()
    ctx.lifespan_context.workflows[wfset_id] = {
        "type": "workflowset",
        "workflowset": wf_set,
        "formulas": formulas,
        "model_specs": model_specs,
        "recipe_steps": recipe_steps or [],
        "n_workflows": (
            len(wf_set.workflows)
            if hasattr(wf_set, "workflows")
            else len(formulas) * len(model_specs)
        ),
    }

    n_wf = ctx.lifespan_context.workflows[wfset_id]["n_workflows"]
    combos = []
    for f in formulas:
        for spec in model_specs:
            combos.append(
                {
                    "formula": f[:40],
                    "model": spec["model_type"],
                    "engine": spec["engine"],
                }
            )
    combo_df = pd.DataFrame(combos)

    parts = [
        f"### WorkflowSet Created",
        f"- **workflowset_id**: `{wfset_id}`",
        f"- **Formulas**: {len(formulas)}",
        f"- **Models**: {len(model_specs)}",
        f"- **Total workflows**: {n_wf}",
    ]
    if recipe_steps:
        step_names = [s.get("step", "?") for s in recipe_steps]
        parts.append(f"- **Recipe steps**: {', '.join(step_names)}")
    parts.extend(
        [
            "",
            dataframe_to_markdown(combo_df, title="Workflow Combinations"),
            "",
            "**Next step**: Use `fit_workflowset` to evaluate all combinations with CV",
        ]
    )
    return "\n".join(parts)


# ===========================================================================
# workflow templates (R15)
# ===========================================================================


@mcp.tool()
@handle_tool_error
def list_workflow_templates(ctx: Context) -> str:
    """List the in-memory Core tabular and Hybrid TS workflow templates.

    Templates are Python builders, not recipe JSON. Use
    ``create_workflow_from_template`` to materialise one.
    """
    from py_workflowsets.templates import list_templates

    rows = list_templates()
    frame = pd.DataFrame(rows)
    return "\n".join(
        [
            "### Workflow templates",
            dataframe_to_markdown(frame, title="Templates"),
            "",
            "Call `create_workflow_from_template` with `template_id` and `formula`.",
            "Hybrid TS also requires `date_col`.",
        ]
    )


@mcp.tool()
@handle_tool_error
def create_workflow_from_template(
    ctx: Context,
    template_id: str,
    formula: str,
    date_col: Optional[str] = None,
) -> str:
    """Create a WorkflowSet from a named in-memory template.

    Parameters
    ----------
    template_id : str
        ``core_tabular`` or ``hybrid_ts``.
    formula : str
        R-style formula, for example ``"y ~ ."``.
    date_col : str, optional
        Required for ``hybrid_ts``.
    """
    from py_workflowsets.templates import workflowset_from_template

    if template_id not in {"core_tabular", "hybrid_ts"}:
        raise MCPToolError(
            f"Unknown template_id {template_id!r}",
            "template_id must be core_tabular or hybrid_ts",
            "Call list_workflow_templates to see the catalogue",
        )
    try:
        wf_set = workflowset_from_template(template_id, formula, date_column=date_col)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to build template {template_id}: {exc}",
            "The template builder rejected the arguments or every optional engine was missing",
            "Check formula syntax and, for hybrid_ts, pass date_col",
        ) from exc

    wfset_id = _gen_wfset_id()
    model_types = sorted({wf.spec.model_type for wf in wf_set.workflows.values()})
    ctx.lifespan_context.workflows[wfset_id] = {
        "type": "workflowset",
        "workflowset": wf_set,
        "formulas": [formula],
        "model_specs": [{"model_type": name} for name in model_types],
        "recipe_steps": [],
        "template_id": template_id,
        "n_workflows": len(wf_set.workflows),
    }
    return "\n".join(
        [
            "### WorkflowSet created from template",
            f"- **workflowset_id**: `{wfset_id}`",
            f"- **template_id**: `{template_id}`",
            f"- **formula**: `{formula}`",
            f"- **models**: {', '.join(model_types)}",
            f"- **Total workflows**: {len(wf_set.workflows)}",
            "",
            "**Next step**: Use `fit_workflowset` to evaluate the set",
        ]
    )


# ===========================================================================
# from_cross_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def from_cross_workflowset(
    ctx: Context,
    formulas: list[str],
    model_specs: list[dict],
    recipe_steps: list[list[dict]] | None = None,
    dataset_id: str = "",
) -> str:
    """Create a WorkflowSet using WorkflowSet.from_cross() for all combinations.

    Use when comparing multiple models or formula variations, especially when
    recipes are involved. For a single model, use build_and_fit_workflow instead.

    Generates the Cartesian product of all preprocessors (formulas and/or
    recipes) x all models. If recipe_steps is provided, each inner list
    becomes a separate Recipe preprocessor that is crossed with all models
    alongside the formulas.

    Parameters
    ----------
    formulas : list[str]
        List of R-style formulas, e.g. ["y ~ x1 + x2", "y ~ x1"].
    model_specs : list[dict]
        List of model specifications. Each dict must have:
        - "model_type": str (e.g. "linear_reg", "boost_tree")
        - "engine": str (default "sklearn")
        - "params": optional dict of hyperparameters. ``mode`` and
          ``quantile_levels`` in that dict are applied with ``set_mode``
          and are not factory arguments.
    recipe_steps : list[list[dict]], optional
        List of recipe step lists. Each inner list defines one Recipe:
        [{"step": "step_normalize", "columns": ["x1"], "params": {}}].
        Each Recipe is crossed with all models alongside the formulas.
    dataset_id : str, optional
        ID of a loaded dataset. When provided, recipes are built using
        this dataset as a template (ensuring column names and types match).
        When omitted, a minimal dummy DataFrame is used instead.

    Returns
    -------
    str
        workflowset_id and summary of all workflow combinations.
    """
    if not formulas and not recipe_steps:
        raise MCPToolError(
            "No preprocessors provided",
            "At least one formula or recipe_steps list is required",
            "Provide formulas=['y ~ x1 + x2'] and/or recipe_steps=[[{'step': 'step_normalize', ...}]]",
        )
    if not model_specs:
        raise MCPToolError(
            "No model specs provided",
            "model_specs must be a non-empty list of model specification dicts",
            "Example: [{'model_type': 'linear_reg', 'engine': 'sklearn'}]",
        )

    # Validate and build model specs
    models = []
    model_labels = []
    for spec in model_specs:
        if "model_type" not in spec:
            raise MCPToolError(
                "Missing 'model_type' in model spec",
                f"Got: {spec}",
                "Each spec must have 'model_type' and optionally 'engine'/'params'",
            )
        model_type = spec["model_type"]
        engine = spec.get("engine", "sklearn")
        params = spec.get("params", {})
        model_func = _import_model_func(model_type)
        try:
            ms = build_model_spec(model_func, engine, params, default_unknown=False)
            models.append(ms)
            model_labels.append({"model_type": model_type, "engine": engine})
        except Exception as exc:
            raise MCPToolError(
                f"Failed to create model spec '{model_type}/{engine}': {exc}",
                f"Could not create {model_type} with engine={engine} and params={params}",
                "Use list_models and list_engines to see valid model types, engines, and parameters",
            ) from exc

    # Build recipes from recipe_steps if provided
    recipes_dict = {}
    if recipe_steps:
        from py_recipes.recipe import Recipe

        # We need a formula to create a Recipe; use the first formula
        base_formula = formulas[0] if formulas else "y ~ ."
        # Use real data when available for correct column names/types;
        # fall back to a minimal dummy when no dataset_id is provided.
        if dataset_id and dataset_id.strip():
            template_df = ctx.lifespan_context.datasets.get(dataset_id)
        else:
            template_df = pd.DataFrame({"y": [0.0], "x": [0.0]})

        for i, steps in enumerate(recipe_steps):
            step_names = [s.get("step", "?") for s in steps]
            recipe_name = f"recipe_{i + 1}"
            try:
                rec = Recipe(base_formula, template_df)
                for step_spec in steps:
                    step_name = step_spec.get("step")
                    if not step_name:
                        raise MCPToolError(
                            "Recipe step missing 'step' key",
                            f"In recipe_steps[{i}]: each dict must have a 'step' key",
                            "Example: {'step': 'step_normalize', 'columns': ['x1'], 'params': {}}",
                        )
                    # H-1: omitted/empty columns must be None so the step's
                    # default selector (all_numeric_predictors + univariate
                    # fallback) applies. An explicit [] -> silent no-op step.
                    columns = step_spec.get("columns") or None
                    step_params = step_spec.get("params", {})
                    step_method = getattr(rec, step_name, None)
                    if step_method is None:
                        raise MCPToolError(
                            f"Unknown recipe step '{step_name}'",
                            f"No method named '{step_name}' exists on the Recipe class",
                            "Use list_recipe_steps to see available steps",
                        )
                    rec = step_method(columns, **step_params)
                recipes_dict[recipe_name] = rec
            except MCPToolError:
                raise
            except Exception as exc:
                raise MCPToolError(
                    f"Failed to build recipe_{i + 1} ({', '.join(step_names)}): {exc}",
                    "Check that all step names, columns, and params are valid",
                    "Use list_recipe_steps to see available steps",
                ) from exc

    # Call WorkflowSet.from_cross()
    from py_workflowsets.workflowset import WorkflowSet

    try:
        wf_set = WorkflowSet.from_cross(
            formulas=formulas if formulas else None,
            recipes=recipes_dict if recipes_dict else None,
            models=models,
        )
    except Exception as exc:
        raise MCPToolError(
            f"WorkflowSet.from_cross() failed: {exc}",
            "The cross product of preprocessors and models could not be created",
            "Check that formulas, recipes, and model specs are valid",
        ) from exc

    # Count workflows
    n_wf = len(wf_set.workflows) if hasattr(wf_set, "workflows") else 0

    # Store in workflows dict
    wfset_id = _gen_wfset_id()
    ctx.lifespan_context.workflows[wfset_id] = {
        "type": "workflowset",
        "workflowset": wf_set,
        "formulas": formulas,
        "model_specs": model_specs,
        "recipe_steps": recipe_steps or [],
        "n_workflows": n_wf,
    }

    # Build combination table from the WorkflowSet info DataFrame
    combo_rows = []
    if hasattr(wf_set, "info") and wf_set.info is not None and not wf_set.info.empty:
        for _, row in wf_set.info.iterrows():
            combo_rows.append(
                {
                    "name": row.get("wflow_id", ""),
                    "preprocessor": row.get("preprocessor", ""),
                    "model": row.get("model", ""),
                }
            )
    else:
        # Fallback: enumerate from inputs
        for f in formulas:
            for ml in model_labels:
                combo_rows.append(
                    {
                        "name": f"formula_x_{ml['model_type']}",
                        "preprocessor": f[:40],
                        "model": f"{ml['model_type']}/{ml['engine']}",
                    }
                )

    combo_df = pd.DataFrame(combo_rows) if combo_rows else pd.DataFrame()

    parts = [
        f"### WorkflowSet Created (from_cross)",
        f"- **workflowset_id**: `{wfset_id}`",
        f"- **Formulas**: {len(formulas)}",
        f"- **Recipes**: {len(recipes_dict)}",
        f"- **Models**: {len(model_specs)}",
        f"- **Total workflows**: {n_wf}",
    ]

    if combo_df is not None and not combo_df.empty:
        parts.extend(
            [
                "",
                dataframe_to_markdown(combo_df, title="Workflow Combinations"),
            ]
        )

    parts.extend(
        [
            "",
            "**Next step**: Use `fit_workflowset` to evaluate all combinations with CV",
        ]
    )
    return "\n".join(parts)


# ===========================================================================
# fit_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_workflowset(
    ctx: Context,
    workflowset_id: str,
    dataset_id: str,
    cv_folds: int = 5,
    metrics: Optional[list[str]] = None,
    date_column: str = "",
) -> str:
    """Evaluate all workflows in a WorkflowSet using cross-validation.

    Fits each workflow on each CV fold and computes metrics, enabling
    fair comparison across different formula/model combinations.

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset.
    dataset_id : str
        ID of a dataset from load_dataset.
    cv_folds : int
        Number of cross-validation folds (default 5).
    metrics : list[str], optional
        Metrics to compute (default: ["rmse", "mae", "r_squared"]).
    date_column : str, optional
        Date column for time series CV. If empty, uses standard k-fold.

    Returns
    -------
    str
        Per-workflow metrics and ranking.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)
    wf_set = entry["workflowset"]

    if metrics is None:
        metrics = ["rmse", "mae", "r_squared"]

    # Build metric set
    import py_yardstick.metrics as ym

    metric_funcs = []
    for m in metrics:
        fn = getattr(ym, m, None)
        if fn is None:
            raise MCPToolError(
                f"Unknown metric '{m}'",
                f"No metric function named '{m}' exists in py_yardstick",
                "Use list_metrics to see available metric names",
            )
        metric_funcs.append(fn)

    if not metric_funcs:
        raise MCPToolError(
            "No valid metrics",
            "All specified metrics failed to import",
            "Use list_metrics() to see available metrics",
        )

    try:
        metric_fn = ym.metric_set(*metric_funcs)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to create metric set: {exc}",
            "The provided metrics could not be combined into a metric_set",
            "Use list_metrics to see available metrics and check compatibility",
        ) from exc

    # Create CV splits
    if date_column and date_column in data.columns:
        from py_rsample.time_series_cv import time_series_cv

        try:
            n = len(data)
            initial = max(int(n * 0.5), 30)
            assess = max(int(n * 0.1), 10)
            splits = time_series_cv(
                data,
                date_column=date_column,
                initial=initial,
                assess=assess,
                slice_limit=cv_folds,
            )
        except Exception as exc:
            raise MCPToolError(
                f"Failed to create time series CV splits: {exc}",
                "Time series cross-validation could not be created with the given parameters",
                "Check that date_column contains valid dates and the dataset has enough rows",
            ) from exc
    else:
        from py_rsample.vfold_cv import vfold_cv

        try:
            splits = vfold_cv(data, v=cv_folds)
        except Exception as exc:
            raise MCPToolError(
                f"Failed to create CV splits: {exc}",
                "K-fold cross-validation could not be created",
                "Check that the dataset has enough rows for the requested number of folds",
            ) from exc

    # Fit resamples - WorkflowSet.fit_resamples takes (resamples, metrics)
    try:
        results = wf_set.fit_resamples(splits, metric_fn)
    except Exception as exc:
        raise MCPToolError(
            f"WorkflowSet evaluation failed: {exc}",
            "One or more workflows could not be fitted on the CV folds",
            "Check that all formulas and models are compatible with the data. "
            "Use explore_dataset to verify column names match the formulas",
        ) from exc

    # Store results
    entry["results"] = results
    entry["dataset_id"] = dataset_id

    # Collect and display metrics
    try:
        collected = results.collect_metrics()
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect metrics: {exc}",
            "Metrics could not be aggregated from the CV results",
            "Try running fit_workflowset again with different parameters",
        ) from exc

    parts = [
        f"### WorkflowSet Evaluation Results",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Dataset**: `{dataset_id}` ({len(data)} rows)",
        f"- **CV folds**: {cv_folds}",
        f"- **Metrics**: {', '.join(metrics)}",
        "",
    ]

    if collected is not None and not collected.empty:
        parts.append(dataframe_to_markdown(collected, title="Cross-Validation Metrics"))

    # Rank results
    try:
        ranked = results.rank_results()
        if ranked is not None and not ranked.empty:
            parts.append("")
            parts.append(dataframe_to_markdown(ranked.head(10), title="Ranked Results"))
    except Exception:
        pass

    parts.append("")
    parts.append(
        "**Next steps**: Use `rank_workflowset` to rank by specific metric, "
        "or `collect_workflowset_metrics` for detailed breakdown"
    )

    return "\n".join(parts)


# ===========================================================================
# rank_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def rank_workflowset(
    ctx: Context,
    workflowset_id: str,
    metric: str = "rmse",
    n: int = 10,
) -> str:
    """Rank workflows in a fitted WorkflowSet by a specific metric.

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset (must be fitted via fit_workflowset).
    metric : str
        Metric to rank by (default "rmse"). Use list_metrics to see options.
    n : int
        Number of top results to show (default 10).

    Returns
    -------
    str
        Ranked table of workflows from best to worst.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    results = entry.get("results")
    if results is None:
        raise MCPToolError(
            "WorkflowSet has not been evaluated yet",
            "Ranking requires CV results from fit_workflowset",
            "Use fit_workflowset first to run cross-validation",
        )

    try:
        ranked = results.rank_results(metric=metric)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to rank by '{metric}': {exc}",
            "The metric may not be present in the CV results",
            "Use list_metrics to see available metrics, or use collect_workflowset_metrics to check which metrics were computed",
        ) from exc

    if ranked is None or ranked.empty:
        return f"No ranking available for metric '{metric}'."

    parts = [
        f"### WorkflowSet Ranking",
        f"- **Ranked by**: {metric}",
        f"- **Showing**: top {min(n, len(ranked))} of {len(ranked)} workflows",
        "",
        dataframe_to_markdown(ranked.head(n), title=f"Top {n} by {metric}"),
    ]

    # Highlight the best
    best = ranked.iloc[0]
    parts.append(f"\n**Best workflow**: {best.get('wflow_id', best.name)}")

    return "\n".join(parts)


# ===========================================================================
# collect_workflowset_metrics
# ===========================================================================


@mcp.tool()
@handle_tool_error
def collect_workflowset_metrics(
    ctx: Context,
    workflowset_id: str,
    summarize: bool = True,
) -> str:
    """Collect all metrics from a fitted WorkflowSet.

    Returns detailed metrics for each workflow, optionally summarized
    across CV folds.

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset (must be fitted via fit_workflowset).
    summarize : bool
        If True (default), show mean metrics across folds.
        If False, show per-fold metrics.

    Returns
    -------
    str
        Metrics table with all workflows and metrics.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    results = entry.get("results")
    if results is None:
        raise MCPToolError(
            "WorkflowSet has not been evaluated yet",
            "Metrics collection requires CV results from fit_workflowset",
            "Use fit_workflowset first to run cross-validation",
        )

    try:
        collected = results.collect_metrics(summarize=summarize)
    except TypeError as e:
        # Some versions don't support summarize kwarg; fall back
        logger.warning(f"collect_metrics format issue: {e}")
        try:
            collected = results.collect_metrics()
        except Exception as exc:
            raise MCPToolError(
                f"Failed to collect metrics: {exc}",
                "Metrics could not be aggregated from the CV results",
                "Try running fit_workflowset again with different parameters",
            ) from exc
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect metrics: {exc}",
            "Metrics could not be aggregated from the CV results",
            "Try running fit_workflowset again with different parameters",
        ) from exc

    if collected is None or collected.empty:
        return "No metrics collected."

    parts = [
        f"### WorkflowSet Metrics",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Summarized**: {'yes' if summarize else 'no (per-fold)'}",
        "",
        dataframe_to_markdown(collected, max_rows=100, title="Metrics"),
    ]
    return "\n".join(parts)


# ===========================================================================
# fit_workflowset_models
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_workflowset_models(
    ctx: Context,
    workflowset_id: str,
    dataset_id: str,
    test_prop: float = 0.2,
    date_column: str = "",
) -> str:
    """Fit each workflow in a WorkflowSet as individual models.

    Unlike fit_workflowset (which does cross-validation), this fits each
    formula/model combination on a train/test split and registers each as
    a separate model_id. Use extract_outputs on each model_id to get
    coefficients, p-values, and detailed statistics.

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset.
    dataset_id : str
        ID of a dataset from load_dataset.
    test_prop : float
        Proportion of data for testing (default 0.2).
    date_column : str, optional
        Date column for time series split. If empty, uses simple split.

    Returns
    -------
    str
        List of model_ids with per-model test metrics.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)
    formulas = entry["formulas"]
    model_specs = entry["model_specs"]
    recipe_steps = entry.get("recipe_steps", [])

    # Split data
    if date_column and date_column in data.columns:
        from py_rsample.initial_split import initial_time_split

        split = initial_time_split(data, prop=1 - test_prop, date_column=date_column)
    else:
        from py_rsample.initial_split import initial_time_split

        split = initial_time_split(data, prop=1 - test_prop)
    train_data = split.training()
    test_data = split.testing()

    from py_workflows.workflow import Workflow

    fitted_models = []
    errors = []

    for formula in formulas:
        for spec_dict in model_specs:
            model_type = spec_dict["model_type"]
            engine = spec_dict["engine"]
            params = spec_dict.get("params", {})
            label = f"{formula[:30]}_{model_type}_{engine}"

            try:
                model_func = _import_model_func(model_type)
                spec = build_model_spec(model_func, engine, params, default_unknown=False)

                wf = Workflow()
                if recipe_steps:
                    from py_mcp.tools.modeling import _build_recipe

                    recipe = _build_recipe(formula, train_data, recipe_steps)
                    wf = wf.add_recipe(recipe).add_model(spec)
                else:
                    wf = wf.add_formula(formula).add_model(spec)
                wf_fit = wf.fit(train_data)
                wf_fit = wf_fit.evaluate(test_data, inplace=True)

                # Compute test metrics
                preds = wf_fit.predict(test_data)
                outcome_col = formula.split("~")[0].strip()
                truth = test_data[outcome_col].values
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

                model_id = ctx.lifespan_context.models.register(
                    fitted_object=wf_fit,
                    model_type=model_type,
                    engine=engine,
                    metadata={
                        "formula": formula,
                        "dataset_id": dataset_id,
                        "workflowset_id": workflowset_id,
                        "test_prop": test_prop,
                        "recipe_steps": (
                            [s.get("step") for s in recipe_steps] if recipe_steps else []
                        ),
                        "test_metrics": {"rmse": rmse_val, "mae": mae_val, "r_squared": r2_val},
                    },
                )

                # Cache extract_outputs for immediate use by comparison/filter tools
                try:
                    outputs_df, coefs_df, stats_df = wf_fit.extract_outputs()
                    ctx.lifespan_context.results.store(model_id, outputs_df, coefs_df, stats_df)
                except Exception:
                    pass  # Non-critical; extract_outputs can be called later

                fitted_models.append(
                    {
                        "model_id": model_id,
                        "formula": formula[:40],
                        "model": model_type,
                        "engine": engine,
                        "rmse": round(rmse_val, 4),
                        "mae": round(mae_val, 4),
                        "r_squared": round(r2_val, 4),
                    }
                )

            except Exception as exc:
                errors.append(f"- {label}: {exc}")

    if not fitted_models:
        raise MCPToolError(
            "All workflows failed to fit",
            "\n".join(errors) if errors else "Unknown error",
            "Check that formulas and models are compatible with the data. "
            "Use explore_dataset to verify column names match the formulas",
        )

    results_df = pd.DataFrame(fitted_models)

    parts = [
        f"### WorkflowSet Models Fitted",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Dataset**: `{dataset_id}` ({len(data)} rows)",
        f"- **Train**: {len(train_data)} rows | **Test**: {len(test_data)} rows",
        f"- **Models fitted**: {len(fitted_models)} of {len(formulas) * len(model_specs)}",
        "",
        dataframe_to_markdown(results_df, title="Fitted Models"),
    ]

    if errors:
        parts.extend(["", f"**Errors** ({len(errors)}):", *errors])

    parts.extend(
        [
            "",
            "**Next steps**:",
            "- `extract_outputs(model_id)` — coefficients, p-values, stats for one model",
            "- `extract_model_comparison(model_ids)` — compare all models side-by-side",
            "- `filter_coefficients(model_ids)` — find significant predictors",
        ]
    )

    return "\n".join(parts)


# ===========================================================================
# extract_model_comparison
# ===========================================================================


@mcp.tool()
@handle_tool_error
def extract_model_comparison(
    ctx: Context,
    model_ids: list[str],
    section: Literal["all", "coefficients", "stats", "outputs"] = "all",
) -> str:
    """Extract and compare outputs across multiple fitted models.

    Calls extract_outputs() on each model and combines results into
    comparison tables with a model_id column. Useful for comparing
    coefficients, p-values, and performance across models.

    Parameters
    ----------
    model_ids : list[str]
        List of model IDs from build_and_fit_workflow or fit_workflowset_models.
    section : str
        What to show: "all", "coefficients", "stats", or "outputs".

    Returns
    -------
    str
        Combined markdown tables across all models.
    """
    if not model_ids:
        raise MCPToolError(
            "No model_ids provided",
            "model_ids must be a non-empty list of fitted model IDs",
            "Use list_registered_models to see available model IDs",
        )

    valid_sections = {"all", "coefficients", "stats", "outputs"}
    if section not in valid_sections:
        raise MCPToolError(
            f"Invalid section '{section}'",
            f"Must be one of: {', '.join(sorted(valid_sections))}",
            "Use 'all' to see coefficients, stats, and outputs together",
        )

    all_outputs = []
    all_coefs = []
    all_stats = []
    failed = []

    for mid in model_ids:
        try:
            # Check cache first
            cached = ctx.lifespan_context.results.get(mid)
            if cached is not None:
                outputs, coefficients, stats = cached
            else:
                wf_fit = ctx.lifespan_context.models.get(mid)
                outputs, coefficients, stats = wf_fit.extract_outputs()
                ctx.lifespan_context.results.store(mid, outputs, coefficients, stats)

            if outputs is not None and len(outputs) > 0:
                out = outputs.copy()
                out.insert(0, "model_id", mid)
                all_outputs.append(out)

            if coefficients is not None and len(coefficients) > 0:
                coef = coefficients.copy()
                coef.insert(0, "model_id", mid)
                all_coefs.append(coef)

            if stats is not None and len(stats) > 0:
                st = stats.copy()
                st.insert(0, "model_id", mid)
                all_stats.append(st)

        except Exception as exc:
            failed.append(f"- `{mid}`: {exc}")

    parts = [
        f"### Model Comparison ({len(model_ids) - len(failed)} of {len(model_ids)} models)",
        "",
    ]

    if section in ("all", "coefficients") and all_coefs:
        combined_coefs = pd.concat(all_coefs, ignore_index=True)
        # Show key columns for comparison
        display_cols = [
            "model_id",
            "variable",
            "coefficient",
            "std_error",
            "p_value",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ]
        available = [c for c in display_cols if c in combined_coefs.columns]
        parts.append(
            dataframe_to_markdown(
                combined_coefs[available], max_rows=200, title="Coefficients Comparison"
            )
        )
        parts.append("")

    if section in ("all", "stats") and all_stats:
        combined_stats = pd.concat(all_stats, ignore_index=True)
        parts.append(
            dataframe_to_markdown(combined_stats, max_rows=100, title="Model Statistics Comparison")
        )
        parts.append("")

    if section == "outputs" and all_outputs:
        combined_outputs = pd.concat(all_outputs, ignore_index=True)
        parts.append(
            dataframe_to_markdown(combined_outputs, max_rows=50, title="Observation Outputs")
        )
        parts.append("")

    if failed:
        parts.extend(["**Failed models**:", *failed, ""])

    if not all_coefs and not all_stats and not all_outputs:
        parts.append("No outputs could be extracted from the provided models.")

    return "\n".join(parts)


# ===========================================================================
# filter_coefficients
# ===========================================================================


@mcp.tool()
@handle_tool_error
def filter_coefficients(
    ctx: Context,
    model_ids: list[str],
    p_value_max: float = 0.05,
    vif_max: float = 10.0,
    min_abs_coefficient: float = 0.0,
    show_significant_only: bool = True,
    model_level_filter: bool = False,
) -> str:
    """Filter and analyze coefficients across models by statistical significance.

    Extracts coefficients from each model and filters by p-value, VIF,
    and minimum coefficient magnitude. Summarizes which models have
    all-significant predictors and flags potential multicollinearity.

    Parameters
    ----------
    model_ids : list[str]
        List of model IDs.
    p_value_max : float
        Maximum p-value threshold for significance (default 0.05).
    vif_max : float
        Maximum VIF before flagging multicollinearity (default 10.0).
    min_abs_coefficient : float
        Minimum absolute coefficient value to include (default 0.0).
    show_significant_only : bool
        If True, only show significant predictors. If False, show all
        with a significance flag column.
    model_level_filter : bool
        If True, instead of filtering individual coefficient rows, return
        ONLY models where every coefficient with a non-NaN p_value has
        p_value <= p_value_max AND every predictor row (excluding Intercept)
        with a non-NaN vif has vif <= vif_max. The summary shows PASS/FAIL
        per model. Default False preserves the existing row-level behaviour.

    Returns
    -------
    str
        Filtered coefficients table with significance analysis.
    """
    if not model_ids:
        raise MCPToolError(
            "No model_ids provided",
            "model_ids must be a non-empty list of fitted model IDs",
            "Use list_registered_models to see available model IDs",
        )

    all_coefs = []
    all_stats = []

    for mid in model_ids:
        try:
            cached = ctx.lifespan_context.results.get(mid)
            if cached is not None:
                _, coefficients, stats = cached
            else:
                wf_fit = ctx.lifespan_context.models.get(mid)
                outputs, coefficients, stats = wf_fit.extract_outputs()
                ctx.lifespan_context.results.store(mid, outputs, coefficients, stats)

            if coefficients is not None and len(coefficients) > 0:
                coef = coefficients.copy()
                coef.insert(0, "model_id", mid)
                all_coefs.append(coef)

            if stats is not None and len(stats) > 0:
                st = stats.copy()
                st.insert(0, "model_id", mid)
                all_stats.append(st)
        except Exception:
            pass

    if not all_coefs:
        raise MCPToolError(
            "No coefficients could be extracted",
            "The models may not support coefficient extraction (e.g., tree-based models)",
            "Try using linear_reg or other parametric models that provide coefficients",
        )

    combined = pd.concat(all_coefs, ignore_index=True)

    # Classify rows
    has_pvalue = (
        combined["p_value"].notna()
        if "p_value" in combined.columns
        else pd.Series(False, index=combined.index)
    )
    has_vif = (
        combined["vif"].notna()
        if "vif" in combined.columns
        else pd.Series(False, index=combined.index)
    )

    # Add significance flags
    combined["significant"] = np.where(
        has_pvalue,
        combined["p_value"] <= p_value_max,
        None,  # NaN p-value = not applicable (tree models)
    )
    combined["high_vif"] = np.where(
        has_vif,
        combined["vif"] > vif_max,
        None,
    )

    # -----------------------------------------------------------------------
    # Model-level filter: keep only models where ALL coefficients pass
    # -----------------------------------------------------------------------
    if model_level_filter:
        passing_model_ids = []
        model_level_rows = []
        for mid in model_ids:
            mc = combined[combined["model_id"] == mid]
            if mc.empty:
                model_level_rows.append(
                    {"model_id": mid, "verdict": "FAIL", "reason": "no coefficients"}
                )
                continue

            # p-value check: every row with a non-NaN p_value must be <= threshold
            if "p_value" in mc.columns:
                p_rows = mc[mc["p_value"].notna()]
                p_fails = int((p_rows["p_value"] > p_value_max).sum())
            else:
                p_fails = 0

            # VIF check: every predictor row (excluding Intercept) with non-NaN vif must be <= vif_max
            if "vif" in mc.columns:
                pred_rows = (
                    mc[mc.get("variable", mc.get("term", mc.index)).astype(str) != "Intercept"]
                    if "variable" in mc.columns
                    else mc
                )
                vif_rows = pred_rows[pred_rows["vif"].notna()]
                vif_fails = int((vif_rows["vif"] > vif_max).sum())
            else:
                vif_fails = 0

            passes = p_fails == 0 and vif_fails == 0
            reason = []
            if p_fails:
                reason.append(f"{p_fails} insig p-value(s)")
            if vif_fails:
                reason.append(f"{vif_fails} high VIF(s)")

            model_level_rows.append(
                {
                    "model_id": mid,
                    "verdict": "PASS" if passes else "FAIL",
                    "p_value_failures": p_fails,
                    "vif_failures": vif_fails,
                    "reason": ", ".join(reason) if reason else "all pass",
                }
            )
            if passes:
                passing_model_ids.append(mid)

        summary_df = pd.DataFrame(model_level_rows)
        filtered = combined[combined["model_id"].isin(passing_model_ids)].copy()
        display_cols = [
            "model_id",
            "variable",
            "coefficient",
            "std_error",
            "p_value",
            "ci_0.025",
            "ci_0.975",
            "vif",
            "significant",
            "high_vif",
        ]
        available = [c for c in display_cols if c in filtered.columns]

        parts = [
            f"### Coefficient Analysis (model-level filter)",
            f"- **Models analyzed**: {len(model_ids)}",
            f"- **p-value threshold**: {p_value_max}",
            f"- **VIF threshold**: {vif_max}",
            f"- **Passing models**: {len(passing_model_ids)} of {len(model_ids)}",
            "",
            dataframe_to_markdown(summary_df, title="Model PASS/FAIL Summary"),
            "",
        ]

        if not filtered.empty:
            parts.append(
                dataframe_to_markdown(
                    filtered[available], max_rows=200, title="Coefficients (passing models only)"
                )
            )
        else:
            parts.append("No models passed all coefficient criteria.")

        if all_stats:
            combined_stats = pd.concat(all_stats, ignore_index=True)
            # Only keep stats for passing models when model_level_filter is active
            if passing_model_ids:
                combined_stats = combined_stats[combined_stats["model_id"].isin(passing_model_ids)]
            if not combined_stats.empty:
                parts.extend(
                    [
                        "",
                        dataframe_to_markdown(
                            combined_stats, max_rows=100, title="Model Performance (passing models)"
                        ),
                    ]
                )

        return "\n".join(parts)

    # -----------------------------------------------------------------------
    # Row-level filter (original behaviour)
    # -----------------------------------------------------------------------

    # Apply filters
    if show_significant_only:
        mask = pd.Series(True, index=combined.index)
        if "p_value" in combined.columns:
            # Keep rows with p_value <= threshold OR p_value is NaN (tree models)
            mask = mask & (combined["p_value"].isna() | (combined["p_value"] <= p_value_max))
        if min_abs_coefficient > 0 and "coefficient" in combined.columns:
            mask = mask & (combined["coefficient"].abs() >= min_abs_coefficient)
        filtered = combined[mask].copy()
    else:
        filtered = combined.copy()

    # Build summary per model
    summary_rows = []
    for mid in model_ids:
        model_coefs = combined[combined["model_id"] == mid]
        if model_coefs.empty:
            summary_rows.append({"model_id": mid, "status": "no coefficients"})
            continue

        has_p = model_coefs["p_value"].notna().any() if "p_value" in model_coefs.columns else False
        if has_p:
            total = model_coefs["p_value"].notna().sum()
            sig = (model_coefs["p_value"] <= p_value_max).sum()
            insig = total - sig
            vif_issues = (
                int((model_coefs["vif"] > vif_max).sum())
                if "vif" in model_coefs.columns and model_coefs["vif"].notna().any()
                else 0
            )
            summary_rows.append(
                {
                    "model_id": mid,
                    "total_predictors": int(total),
                    "significant": int(sig),
                    "insignificant": int(insig),
                    "high_vif": vif_issues,
                    "all_significant": "yes" if insig == 0 else "no",
                }
            )
        else:
            summary_rows.append(
                {
                    "model_id": mid,
                    "total_predictors": len(model_coefs),
                    "significant": "n/a",
                    "insignificant": "n/a",
                    "high_vif": "n/a",
                    "all_significant": "n/a (tree model)",
                }
            )

    summary_df = pd.DataFrame(summary_rows)

    # Display columns
    display_cols = [
        "model_id",
        "variable",
        "coefficient",
        "std_error",
        "p_value",
        "ci_0.025",
        "ci_0.975",
        "vif",
        "significant",
        "high_vif",
    ]
    available = [c for c in display_cols if c in filtered.columns]

    parts = [
        f"### Coefficient Analysis",
        f"- **Models analyzed**: {len(model_ids)}",
        f"- **p-value threshold**: {p_value_max}",
        f"- **VIF threshold**: {vif_max}",
        f"- **Filter**: {'significant only' if show_significant_only else 'all (with flags)'}",
        "",
        dataframe_to_markdown(summary_df, title="Model Summary"),
        "",
    ]

    if not filtered.empty:
        parts.append(dataframe_to_markdown(filtered[available], max_rows=200, title="Coefficients"))
    else:
        parts.append("No coefficients match the filter criteria.")

    # Include model stats (train/test metrics from extract_outputs)
    if all_stats:
        combined_stats = pd.concat(all_stats, ignore_index=True)
        parts.extend(
            [
                "",
                dataframe_to_markdown(
                    combined_stats, max_rows=100, title="Model Performance (from extract_outputs)"
                ),
            ]
        )

    return "\n".join(parts)


# ===========================================================================
# filter_stats
# ===========================================================================


@mcp.tool()
@handle_tool_error
def filter_stats(
    ctx: Context,
    model_ids: list[str],
    rank_by: str = "rmse",
    max_rmse: Optional[float] = None,
    max_mae: Optional[float] = None,
    min_r_squared: Optional[float] = None,
    split: str = "test",
    overfit_detection: bool = False,
) -> str:
    """Filter and rank models by performance metrics from extract_outputs().

    Extracts the stats DataFrame from each model, pivots metrics into
    columns for easy comparison, applies threshold filters, and ranks
    by the chosen metric. Shows which models pass all thresholds.

    Parameters
    ----------
    model_ids : list[str]
        List of model IDs.
    rank_by : str
        Metric to rank by (default "rmse"). Common: "rmse", "mae", "r_squared".
    max_rmse : float, optional
        Maximum RMSE threshold. Models above this are flagged.
    max_mae : float, optional
        Maximum MAE threshold. Models above this are flagged.
    min_r_squared : float, optional
        Minimum R-squared threshold. Models below this are flagged.
    split : str
        Which split's metrics to use: "test", "train", or "all" (default "test").
    overfit_detection : bool
        If True, fetch both train and test splits for each model and add
        overfit diagnostic columns: ``r2_gap`` (train_r2 - test_r2),
        ``rmse_ratio`` (test_rmse / train_rmse), and ``overfit_risk``
        ("low" / "medium" / "high"). Default False.

    Returns
    -------
    str
        Ranked model performance table with pass/fail flags and, when
        overfit_detection=True, train/test delta columns.
    """
    if not model_ids:
        raise MCPToolError(
            "No model_ids provided",
            "model_ids must be a non-empty list of fitted model IDs",
            "Use list_registered_models to see available model IDs",
        )

    all_stats = []

    for mid in model_ids:
        try:
            cached = ctx.lifespan_context.results.get(mid)
            if cached is not None:
                _, _, stats = cached
            else:
                wf_fit = ctx.lifespan_context.models.get(mid)
                outputs, coefficients, stats = wf_fit.extract_outputs()
                ctx.lifespan_context.results.store(mid, outputs, coefficients, stats)

            if stats is not None and len(stats) > 0:
                st = stats.copy()
                st.insert(0, "model_id", mid)
                all_stats.append(st)
        except Exception:
            pass

    if not all_stats:
        raise MCPToolError(
            "No stats could be extracted from the provided models",
            "None of the models returned a stats DataFrame from extract_outputs()",
            "Try extract_outputs on individual models to diagnose the issue",
        )

    combined = pd.concat(all_stats, ignore_index=True)

    # Filter by split
    if split != "all" and "split" in combined.columns:
        combined = combined[combined["split"] == split].copy()

    if combined.empty:
        return f"No stats found for split='{split}'. Try split='all' or split='train'."

    # Pivot: one row per model_id, metrics as columns
    pivot_rows = []
    for mid in model_ids:
        model_stats = combined[combined["model_id"] == mid]
        if model_stats.empty:
            continue
        row = {"model_id": mid}
        if "metric" in model_stats.columns and "value" in model_stats.columns:
            for _, r in model_stats.iterrows():
                row[r["metric"]] = r["value"]
        # Also include model/group info if available
        for col in ["model", "model_group_name"]:
            if col in model_stats.columns:
                val = model_stats[col].iloc[0]
                if pd.notna(val) and str(val):
                    row[col] = val
        pivot_rows.append(row)

    if not pivot_rows:
        return "No metrics could be pivoted from stats."

    pivot_df = pd.DataFrame(pivot_rows)

    # -----------------------------------------------------------------------
    # Overfit detection: compare train vs test metrics
    # -----------------------------------------------------------------------
    if overfit_detection:
        all_stats_full = pd.concat(all_stats, ignore_index=True) if all_stats else pd.DataFrame()
        # Build per-split pivot for each model
        overfit_rows = []
        for mid in model_ids:
            mc_all = (
                all_stats_full[all_stats_full["model_id"] == mid]
                if not all_stats_full.empty
                else pd.DataFrame()
            )
            row_of = {"model_id": mid}
            for spl in ("train", "test"):
                spl_rows = (
                    mc_all[mc_all["split"] == spl] if "split" in mc_all.columns else pd.DataFrame()
                )
                if (
                    not spl_rows.empty
                    and "metric" in spl_rows.columns
                    and "value" in spl_rows.columns
                ):
                    for _, r in spl_rows.iterrows():
                        row_of[f"{spl}_{r['metric']}"] = r["value"]
            overfit_rows.append(row_of)

        overfit_df = pd.DataFrame(overfit_rows)

        # Compute gap/ratio columns if both train and test R²/RMSE are present
        if "train_r_squared" in overfit_df.columns and "test_r_squared" in overfit_df.columns:
            overfit_df["r2_gap"] = overfit_df["train_r_squared"] - overfit_df["test_r_squared"]
        else:
            overfit_df["r2_gap"] = float("nan")

        if "train_rmse" in overfit_df.columns and "test_rmse" in overfit_df.columns:
            overfit_df["rmse_ratio"] = overfit_df["test_rmse"] / overfit_df["train_rmse"].replace(
                0, float("nan")
            )
        else:
            overfit_df["rmse_ratio"] = float("nan")

        def _overfit_risk(row: pd.Series) -> str:
            gap = row.get("r2_gap", float("nan"))
            ratio = row.get("rmse_ratio", float("nan"))
            gap_ok = pd.isna(gap)
            ratio_ok = pd.isna(ratio)
            if gap_ok and ratio_ok:
                return "unknown"
            gap_val = 0.0 if gap_ok else float(gap)
            ratio_val = 1.0 if ratio_ok else float(ratio)
            if gap_val < 0.05 and ratio_val < 1.2:
                return "low"
            if gap_val < 0.1 and ratio_val < 1.5:
                return "medium"
            return "high"

        overfit_df["overfit_risk"] = overfit_df.apply(_overfit_risk, axis=1)

        # Merge overfit columns into pivot_df
        merge_cols = ["model_id", "r2_gap", "rmse_ratio", "overfit_risk"]
        # Also surface train/test r2 and rmse directly
        for col in ["train_r_squared", "test_r_squared", "train_rmse", "test_rmse"]:
            if col in overfit_df.columns:
                merge_cols.append(col)
        pivot_df = pivot_df.merge(
            overfit_df[[c for c in merge_cols if c in overfit_df.columns]],
            on="model_id",
            how="left",
        )

    # Apply threshold filters
    pivot_df["passes_all"] = True

    if max_rmse is not None and "rmse" in pivot_df.columns:
        pivot_df["rmse_ok"] = pivot_df["rmse"] <= max_rmse
        pivot_df["passes_all"] = pivot_df["passes_all"] & pivot_df["rmse_ok"]

    if max_mae is not None and "mae" in pivot_df.columns:
        pivot_df["mae_ok"] = pivot_df["mae"] <= max_mae
        pivot_df["passes_all"] = pivot_df["passes_all"] & pivot_df["mae_ok"]

    if min_r_squared is not None and "r_squared" in pivot_df.columns:
        pivot_df["r2_ok"] = pivot_df["r_squared"] >= min_r_squared
        pivot_df["passes_all"] = pivot_df["passes_all"] & pivot_df["r2_ok"]

    # Rank by chosen metric
    ascending = rank_by not in ("r_squared", "r_squared_traditional", "adjusted_r_squared")
    if rank_by in pivot_df.columns:
        pivot_df = pivot_df.sort_values(rank_by, ascending=ascending, na_position="last")
        pivot_df.insert(0, "rank", range(1, len(pivot_df) + 1))

    # Count passing models
    n_pass = int(pivot_df["passes_all"].sum())
    n_total = len(pivot_df)
    has_thresholds = any(x is not None for x in [max_rmse, max_mae, min_r_squared])

    parts = [
        f"### Model Performance Ranking",
        f"- **Models**: {n_total}",
        f"- **Ranked by**: {rank_by} ({'ascending' if ascending else 'descending'})",
        f"- **Split**: {split}",
        f"- **Overfit detection**: {'enabled' if overfit_detection else 'disabled'}",
    ]

    if has_thresholds:
        thresholds = []
        if max_rmse is not None:
            thresholds.append(f"RMSE <= {max_rmse}")
        if max_mae is not None:
            thresholds.append(f"MAE <= {max_mae}")
        if min_r_squared is not None:
            thresholds.append(f"R² >= {min_r_squared}")
        parts.append(f"- **Thresholds**: {', '.join(thresholds)}")
        parts.append(f"- **Passing**: {n_pass} of {n_total}")

    parts.append("")
    parts.append(dataframe_to_markdown(pivot_df, max_rows=100, title="Performance"))

    # Highlight best model
    if len(pivot_df) > 0:
        best = pivot_df.iloc[0]
        best_id = best["model_id"]
        best_val = best.get(rank_by, "n/a")
        parts.append(
            f"\n**Best model**: `{best_id}` ({rank_by}={best_val:.4f})"
            if isinstance(best_val, (int, float))
            else f"\n**Best model**: `{best_id}`"
        )

    if has_thresholds and n_pass > 0:
        passing_ids = pivot_df[pivot_df["passes_all"]]["model_id"].tolist()
        parts.append(
            f"\n**Models passing all thresholds**: {', '.join(f'`{m}`' for m in passing_ids)}"
        )

    return "\n".join(parts)


# ===========================================================================
# fit_workflowset_nested
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_workflowset_nested(
    ctx: Context,
    workflowset_id: str,
    dataset_id: str,
    group_col: str,
    date_column: str = "",
    per_group_prep: bool = True,
    min_group_size: int = 30,
) -> str:
    """Fit all workflows in a WorkflowSet per group (nested/panel modeling).

    Fits a separate model for each group within each workflow, enabling
    group-specific model parameters. Use this when different groups may
    have different relationships (e.g., one model per store, per region).

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset.
    dataset_id : str
        ID of a dataset from load_dataset.
    group_col : str
        Column name containing group identifiers (e.g., "store_id", "region").
    date_column : str, optional
        Date column name (informational, passed through to underlying methods).
    per_group_prep : bool
        If True, prepare the recipe separately per group so per-group statistics
        never leak across groups (default True for leak-safety). Pass False to prep
        the recipe once globally for speed on runs with many groups.
    min_group_size : int
        Minimum samples per group for per-group preprocessing (default 30).

    Returns
    -------
    str
        Groups found, workflows x groups matrix, and per-workflow summary.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)
    wf_set = entry["workflowset"]

    # Validate group column
    if group_col not in data.columns:
        raise MCPToolError(
            f"Group column '{group_col}' not found in dataset",
            f"Available columns: {list(data.columns)}",
            "Check the column name spelling. Use explore_dataset to see all columns",
        )

    groups = data[group_col].nunique()
    if groups < 2:
        raise MCPToolError(
            f"Group column '{group_col}' has only {groups} unique value(s)",
            "Need at least 2 groups for nested modeling",
            "Choose a column with multiple distinct values",
        )

    # Fit nested
    try:
        results = wf_set.fit_nested(
            data,
            group_col=group_col,
            per_group_prep=per_group_prep,
            min_group_size=min_group_size,
            suppress_warnings=True,
        )
    except Exception as exc:
        raise MCPToolError(
            f"Nested fitting failed: {exc}",
            "Check that all formulas and models are compatible with the data",
            "Ensure each group has enough observations",
        ) from exc

    # Store results
    entry["nested_results"] = results
    entry["dataset_id"] = dataset_id

    # Build output
    group_names = sorted(data[group_col].unique())
    group_sizes = data.groupby(group_col).size().to_dict()
    n_workflows = entry["n_workflows"]

    parts = [
        f"### WorkflowSet Nested Fitting Results",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Dataset**: `{dataset_id}` ({len(data)} rows)",
        f"- **Group column**: `{group_col}` ({groups} groups)",
        f"- **Workflows**: {n_workflows}",
        f"- **Per-group prep**: {per_group_prep}",
        "",
    ]

    # Group summary table
    group_df = pd.DataFrame(
        {
            "group": group_names,
            "n_rows": [group_sizes.get(g, 0) for g in group_names],
        }
    )
    parts.append(dataframe_to_markdown(group_df, title="Groups"))

    # Collect metrics if available
    try:
        collected = results.collect_metrics(by_group=False)
        if collected is not None and not collected.empty:
            parts.append("")
            parts.append(
                dataframe_to_markdown(
                    collected, max_rows=100, title="Metrics (averaged across groups)"
                )
            )
    except Exception:
        pass

    # Try ranking
    try:
        ranked = results.rank_results()
        if ranked is not None and not ranked.empty:
            parts.append("")
            parts.append(dataframe_to_markdown(ranked.head(10), title="Ranked Results"))
    except Exception:
        pass

    parts.extend(
        [
            "",
            "**Next steps**:",
            "- `collect_workflowset_metrics` — detailed metrics",
            "- `rank_workflowset` — rank by specific metric",
        ]
    )

    return "\n".join(parts)


# ===========================================================================
# fit_workflowset_global
# ===========================================================================


@mcp.tool()
@handle_tool_error
def fit_workflowset_global(
    ctx: Context,
    workflowset_id: str,
    dataset_id: str,
    group_col: str,
    date_column: str = "",
) -> str:
    """Fit all workflows globally with group as a predictor.

    Fits a single model per workflow using all groups pooled together,
    with the group column included as a predictor. Use this when groups
    share similar patterns and can be modeled together.

    Parameters
    ----------
    workflowset_id : str
        ID from create_workflowset.
    dataset_id : str
        ID of a dataset from load_dataset.
    group_col : str
        Column name containing group identifiers (e.g., "store_id", "region").
    date_column : str, optional
        Date column name (informational, passed through to underlying methods).

    Returns
    -------
    str
        Per-workflow summary with metrics from global fitting.
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)
    wf_set = entry["workflowset"]

    # Validate group column
    if group_col not in data.columns:
        raise MCPToolError(
            f"Group column '{group_col}' not found in dataset",
            f"Available columns: {list(data.columns)}",
            "Check the column name spelling. Use explore_dataset to see all columns",
        )

    groups = data[group_col].nunique()
    if groups < 2:
        raise MCPToolError(
            f"Group column '{group_col}' has only {groups} unique value(s)",
            "Need at least 2 groups for global modeling",
            "Choose a column with multiple distinct values",
        )

    # Fit global
    try:
        results = wf_set.fit_global(
            data,
            group_col=group_col,
            suppress_warnings=True,
        )
    except Exception as exc:
        raise MCPToolError(
            f"Global fitting failed: {exc}",
            "One or more workflows could not be fitted globally",
            "Check that all formulas and models are compatible with the data",
        ) from exc

    # Store results
    entry["global_results"] = results
    entry["dataset_id"] = dataset_id

    # Build output
    n_workflows = entry["n_workflows"]

    parts = [
        f"### WorkflowSet Global Fitting Results",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Dataset**: `{dataset_id}` ({len(data)} rows)",
        f"- **Group column**: `{group_col}` ({groups} groups)",
        f"- **Workflows**: {n_workflows}",
        f"- **Mode**: global (group as predictor)",
        "",
    ]

    # Collect metrics if available
    try:
        collected = results.collect_metrics()
        if collected is not None and not collected.empty:
            parts.append(dataframe_to_markdown(collected, max_rows=100, title="Metrics"))
    except Exception:
        pass

    # Try ranking
    try:
        ranked = results.rank_results()
        if ranked is not None and not ranked.empty:
            parts.append("")
            parts.append(dataframe_to_markdown(ranked.head(10), title="Ranked Results"))
    except Exception:
        pass

    parts.extend(
        [
            "",
            "**Next steps**:",
            "- `collect_workflowset_metrics` — detailed metrics",
            "- `rank_workflowset` — rank by specific metric",
        ]
    )

    return "\n".join(parts)


# ===========================================================================
# collect_predictions_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def collect_predictions_workflowset(
    ctx: Context,
    workflowset_id: str,
    split: str = "test",
    max_rows: int = 20,
) -> str:
    """Collect predictions from all workflows in a fitted WorkflowSet.

    Gathers actual values and predictions from all workflows into a single
    comparison table. Useful for examining prediction differences across models.

    Parameters
    ----------
    workflowset_id : str
        ID of a fitted WorkflowSet (from fit_workflowset).
    split : str
        Which split to collect from: "test", "train", or "all" (default "test").
    max_rows : int
        Maximum rows to display (default 20).
    """
    check_max_rows(max_rows)
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    # Try to find results: first in entry["results"], then nested_results, then global_results
    results = entry.get("results") or entry.get("nested_results") or entry.get("global_results")
    if results is None:
        raise MCPToolError(
            "WorkflowSet has not been fitted yet",
            "No results found for this WorkflowSet",
            "Use fit_workflowset, fit_workflowset_nested, or fit_workflowset_global first",
        )

    # Collect predictions
    try:
        if hasattr(results, "collect_predictions"):
            # WorkflowSetResults has collect_predictions()
            preds = results.collect_predictions()
        elif hasattr(results, "collect_outputs"):
            # WorkflowSetNestedResults has collect_outputs()
            preds = results.collect_outputs()
        else:
            raise MCPToolError(
                "Results object does not support prediction collection",
                f"Results type: {type(results).__name__}",
                "This may be a global fitting result. Try using collect_workflowset_metrics instead",
            )
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect predictions: {exc}",
            "The prediction data could not be gathered from the results",
            "Try running fit_workflowset again",
        ) from exc

    if preds is None or (hasattr(preds, "empty") and preds.empty):
        return (
            f"### WorkflowSet Predictions\n"
            f"- **workflowset_id**: `{workflowset_id}`\n"
            f"- **Status**: No predictions available\n\n"
            f"CV-based fitting (fit_workflowset) may not store row-level predictions.\n"
            f"Use fit_workflowset_models for full model fitting with predictions,\n"
            f"or use collect_workflowset_metrics to see CV metric summaries."
        )

    # Filter by split if the column exists and split != "all"
    if split != "all" and "split" in preds.columns:
        preds = preds[preds["split"] == split]
        if preds.empty:
            return f"No predictions found for split='{split}'. Try split='all' to see all data."

    # Identify workflow IDs present
    wflow_col = "wflow_id" if "wflow_id" in preds.columns else None
    workflow_ids = sorted(preds[wflow_col].unique().tolist()) if wflow_col else ["(unknown)"]

    parts = [
        f"### WorkflowSet Predictions",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Split**: {split}",
        f"- **Total rows**: {len(preds)}",
        f"- **Workflows**: {len(workflow_ids)}",
        "",
        dataframe_to_markdown(
            preds.head(max_rows), title=f"Predictions (first {min(max_rows, len(preds))} rows)"
        ),
    ]

    if len(preds) > max_rows:
        parts.append(f"\n*Showing {max_rows} of {len(preds)} rows. Increase max_rows to see more.*")

    return "\n".join(parts)


# ===========================================================================
# autoplot_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def autoplot_workflowset(
    ctx: Context,
    workflowset_id: str,
    metric: str = "rmse",
    top_n: int = 10,
) -> str:
    """Generate a comparison plot for WorkflowSet results.

    Creates a text-based ranked table comparing all workflows by the specified
    metric. Since MCP tools return text, this provides a formatted summary
    rather than a graphical plot.

    Parameters
    ----------
    workflowset_id : str
        ID of a fitted WorkflowSet.
    metric : str
        Metric to plot (default "rmse"). Use collect_workflowset_metrics to see available metrics.
    top_n : int
        Maximum number of workflows to include (default 10).
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first, or list_workflows to see existing IDs",
        )

    # Try to find results (CV results, nested, or global)
    results = entry.get("results") or entry.get("nested_results") or entry.get("global_results")
    if results is None:
        raise MCPToolError(
            "WorkflowSet has not been fitted yet",
            "No results found for this WorkflowSet",
            "Use fit_workflowset, fit_workflowset_nested, or fit_workflowset_global first",
        )

    # Collect metrics
    try:
        if hasattr(results, "collect_metrics"):
            # WorkflowSetResults.collect_metrics(summarize=True)
            # WorkflowSetNestedResults.collect_metrics(by_group=False)
            try:
                collected = results.collect_metrics(summarize=True)
            except TypeError:
                try:
                    collected = results.collect_metrics(by_group=False)
                except TypeError:
                    collected = results.collect_metrics()
        else:
            raise MCPToolError(
                "Results object does not support metric collection",
                f"Results type: {type(results).__name__}",
                "Try using collect_workflowset_metrics instead",
            )
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect metrics: {exc}",
            "Metrics could not be aggregated from results",
            "Try running fit_workflowset again",
        ) from exc

    if collected is None or collected.empty:
        return f"No metrics available for WorkflowSet `{workflowset_id}`."

    # Filter to the specified metric
    if "metric" in collected.columns:
        metric_data = collected[collected["metric"] == metric].copy()
    else:
        return f"No 'metric' column in results. Available columns: {list(collected.columns)}"

    if metric_data.empty:
        available_metrics = sorted(collected["metric"].unique().tolist())
        raise MCPToolError(
            f"Metric '{metric}' not found in results",
            f"Available metrics: {', '.join(available_metrics)}",
            "Use one of the available metrics listed above",
        )

    # Determine sort direction (lower is better for rmse, mae, etc.)
    from py_mcp.tools.tuning import _is_minimize

    ascending = _is_minimize(metric)
    sort_label = "lower is better" if ascending else "higher is better"

    # Sort and take top_n
    value_col = "mean" if "mean" in metric_data.columns else "value"
    metric_data = metric_data.sort_values(value_col, ascending=ascending).head(top_n)

    # Build ranked table
    rank_rows = []
    for rank_num, (_, row) in enumerate(metric_data.iterrows(), 1):
        rank_row = {"rank": rank_num}
        if "wflow_id" in row.index:
            rank_row["wflow_id"] = row["wflow_id"]
        if "preprocessor" in row.index:
            rank_row["preprocessor"] = row["preprocessor"]
        if "model" in row.index:
            rank_row["model"] = row["model"]
        rank_row[metric] = round(float(row[value_col]), 6) if pd.notna(row[value_col]) else None
        if "std" in row.index and pd.notna(row.get("std")):
            rank_row["std"] = round(float(row["std"]), 6)
        rank_rows.append(rank_row)

    ranked_df = pd.DataFrame(rank_rows)

    parts = [
        f"### WorkflowSet Comparison: {metric.upper()}",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Metric**: {metric} ({sort_label})",
        f"- **Showing**: top {len(ranked_df)} of {len(collected[collected['metric'] == metric])} workflows",
        "",
        dataframe_to_markdown(ranked_df, title=f"Ranked by {metric}"),
    ]

    # Highlight the best
    if rank_rows:
        best = rank_rows[0]
        parts.append(
            f"\n**Best**: `{best.get('wflow_id', '?')}` with {metric}={best.get(metric, '?')}"
        )

    return "\n".join(parts)


# ===========================================================================
# extract_best_workflow_nested
# ===========================================================================


@mcp.tool()
@handle_tool_error
def extract_best_workflow_nested(
    ctx: Context,
    workflowset_id: str,
    metric: str = "rmse",
    split: str = "test",
) -> str:
    """Extract the best-performing workflow from nested WorkflowSet results.

    After fitting a WorkflowSet with fit_workflowset_nested, this tool
    identifies which workflow performed best across all groups.

    Parameters
    ----------
    workflowset_id : str
        ID from fit_workflowset_nested.
    metric : str
        Metric to rank by (default "rmse").
    split : str
        Which split to evaluate on (default "test").
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first",
        )

    # Look for nested results specifically
    results = entry.get("nested_results")
    if results is None:
        # Check if it has CV results instead (wrong type)
        if entry.get("results") is not None:
            raise MCPToolError(
                "WorkflowSet has CV results, not nested results",
                "extract_best_workflow_nested requires nested fitting results",
                "Use fit_workflowset_nested first, or use rank_workflowset for CV results",
            )
        if entry.get("global_results") is not None:
            raise MCPToolError(
                "WorkflowSet has global results, not nested results",
                "extract_best_workflow_nested requires nested fitting results",
                "Use fit_workflowset_nested first, or use rank_workflowset for global results",
            )
        raise MCPToolError(
            "WorkflowSet has not been fitted with nested fitting",
            "No nested results found for this WorkflowSet",
            "Use fit_workflowset_nested first",
        )

    # Try using the extract_best_workflow API
    try:
        if hasattr(results, "extract_best_workflow"):
            best_overall = results.extract_best_workflow(metric=metric, split=split, by_group=False)
            best_by_group = results.extract_best_workflow(metric=metric, split=split, by_group=True)

            parts = [
                f"### Best Workflow (Nested)",
                f"- **workflowset_id**: `{workflowset_id}`",
                f"- **Metric**: {metric}",
                f"- **Split**: {split}",
                f"- **Best overall**: `{best_overall}`",
                "",
            ]

            if isinstance(best_by_group, pd.DataFrame) and not best_by_group.empty:
                parts.append(dataframe_to_markdown(best_by_group, title="Best Per Group"))

            return "\n".join(parts)
    except Exception:
        pass  # Fall back to manual approach

    # Fallback: collect metrics and compute best manually
    try:
        metrics_df = results.collect_metrics(by_group=False, split=split)
    except Exception as exc:
        raise MCPToolError(
            f"Failed to collect metrics: {exc}",
            "Could not gather metrics from nested results",
            "Try running fit_workflowset_nested again",
        ) from exc

    if metrics_df is None or metrics_df.empty:
        return f"No metrics available for metric='{metric}' and split='{split}'."

    # Filter to the target metric
    metric_data = metrics_df[metrics_df["metric"] == metric].copy()
    if metric_data.empty:
        available = sorted(metrics_df["metric"].unique().tolist())
        raise MCPToolError(
            f"Metric '{metric}' not found in nested results",
            f"Available metrics: {', '.join(available)}",
            "Use one of the available metrics",
        )

    # Determine sort direction
    from py_mcp.tools.tuning import _is_minimize

    ascending = _is_minimize(metric)

    # Sort and pick best
    value_col = "mean" if "mean" in metric_data.columns else "value"
    metric_data = metric_data.sort_values(value_col, ascending=ascending)
    best_row = metric_data.iloc[0]

    parts = [
        f"### Best Workflow (Nested)",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Metric**: {metric}",
        f"- **Split**: {split}",
        f"- **Best workflow**: `{best_row.get('wflow_id', '?')}`",
        f"- **{metric}**: {round(float(best_row[value_col]), 6)}",
        "",
        dataframe_to_markdown(metric_data.head(5), title=f"Top 5 by {metric}"),
    ]

    return "\n".join(parts)


# ===========================================================================
# compare_conformal_workflowset
# ===========================================================================


@mcp.tool()
@handle_tool_error
def compare_conformal_workflowset(
    ctx: Context,
    workflowset_id: str,
    dataset_id: str,
    alpha: float = 0.05,
    method: str = "split",
) -> str:
    """Compare conformal prediction intervals across workflows in a WorkflowSet.

    Computes conformal prediction intervals for each workflow and compares
    their coverage and interval widths.

    Parameters
    ----------
    workflowset_id : str
        ID of a WorkflowSet.
    dataset_id : str
        ID of dataset to compute intervals on.
    alpha : float
        Significance level (default 0.05 for 95% intervals).
    method : str
        Conformal method: "split", "cv+", "jackknife+", "enbpi", "auto".
    """
    entry = ctx.lifespan_context.workflows.get(workflowset_id)
    if entry is None or entry.get("type") != "workflowset":
        raise MCPToolError(
            f"WorkflowSet '{workflowset_id}' not found",
            "No WorkflowSet with this ID exists in the registry",
            "Use create_workflowset to create a WorkflowSet first",
        )

    data = ctx.lifespan_context.datasets.get(dataset_id)

    # Validate alpha
    if not (0.0 < alpha < 1.0):
        raise MCPToolError(
            f"Invalid alpha value: {alpha}",
            "alpha must be between 0 and 1 (exclusive)",
            "Use alpha=0.05 for 95% prediction intervals, or alpha=0.10 for 90%",
        )

    # Validate method
    valid_methods = {"split", "cv+", "jackknife+", "enbpi", "auto"}
    if method not in valid_methods:
        raise MCPToolError(
            f"Invalid conformal method '{method}'",
            f"Must be one of: {', '.join(sorted(valid_methods))}",
            "Use 'auto' for automatic method selection",
        )

    wf_set = entry["workflowset"]

    # Try using WorkflowSet.compare_conformal()
    try:
        comparison = wf_set.compare_conformal(data, alpha=alpha, method=method)
    except Exception as exc:
        raise MCPToolError(
            f"Conformal comparison failed: {exc}",
            "One or more workflows could not compute conformal intervals",
            "Check that all models are compatible with conformal prediction. "
            "Try method='split' which is the most widely supported",
        ) from exc

    if comparison is None or comparison.empty:
        return f"No conformal comparison results for WorkflowSet `{workflowset_id}`."

    # Format the comparison table
    parts = [
        f"### Conformal Prediction Comparison",
        f"- **workflowset_id**: `{workflowset_id}`",
        f"- **Dataset**: `{dataset_id}` ({len(data)} rows)",
        f"- **Alpha**: {alpha} ({int((1 - alpha) * 100)}% intervals)",
        f"- **Method**: {method}",
        f"- **Workflows compared**: {len(comparison)}",
        "",
        dataframe_to_markdown(comparison, title="Conformal Intervals Comparison"),
    ]

    # Identify best (narrowest intervals)
    if "avg_interval_width" in comparison.columns:
        best_idx = comparison["avg_interval_width"].idxmin()
        best_row = comparison.loc[best_idx]
        wf_label = best_row.get("wflow_id", best_row.get("model", "?"))
        parts.append(
            f"\n**Tightest intervals**: `{wf_label}` "
            f"(avg width: {round(float(best_row['avg_interval_width']), 4)})"
        )
    elif "median_interval_width" in comparison.columns:
        best_idx = comparison["median_interval_width"].idxmin()
        best_row = comparison.loc[best_idx]
        wf_label = best_row.get("wflow_id", best_row.get("model", "?"))
        parts.append(
            f"\n**Tightest intervals**: `{wf_label}` "
            f"(median width: {round(float(best_row['median_interval_width']), 4)})"
        )

    return "\n".join(parts)


# ===========================================================================
# filter_models_combined
# ===========================================================================


@mcp.tool()
@handle_tool_error
def filter_models_combined(
    ctx: Context,
    model_ids: list[str],
    p_value_max: float = 0.05,
    vif_max: float = 20.0,
    max_rmse: Optional[float] = None,
    min_r_squared: Optional[float] = None,
    max_overfit_r2_gap: float = 0.1,
    require_all_significant: bool = True,
    rank_by: str = "rmse",
    split: str = "test",
) -> str:
    """Funnel tool: apply coefficient + stats + overfit criteria simultaneously.

    For each model, checks three independent diagnostic layers and returns
    a consolidated pass/fail table ranked by the chosen metric:

    1. **Coefficient quality** — all p-values <= ``p_value_max`` and all
       predictor VIFs (excluding Intercept) <= ``vif_max``.
    2. **Performance thresholds** — RMSE <= ``max_rmse`` (if set) and
       R² >= ``min_r_squared`` (if set).
    3. **Overfit guard** — train R² minus test R² <= ``max_overfit_r2_gap``.

    Models that pass all active criteria are ranked by ``rank_by``.

    Parameters
    ----------
    model_ids : list[str]
        List of fitted model IDs to evaluate.
    p_value_max : float
        Maximum p-value for all predictors (default 0.05).
    vif_max : float
        Maximum VIF for all predictors excluding Intercept (default 20.0).
    max_rmse : float, optional
        Maximum acceptable test RMSE. No threshold applied when None.
    min_r_squared : float, optional
        Minimum acceptable test R². No threshold applied when None.
    max_overfit_r2_gap : float
        Maximum allowed (train_r2 - test_r2). Default 0.1.
    require_all_significant : bool
        If True (default), all p-values must be <= p_value_max for the
        coefficient check to pass. If False, the p-value criterion is skipped.
    rank_by : str
        Metric column to rank passing models by (default "rmse").
    split : str
        Which stats split to use for performance metrics (default "test").

    Returns
    -------
    str
        Summary table with per-model pass/fail for each criterion plus a
        ranked list of models that pass all active criteria.
    """
    if not model_ids:
        raise MCPToolError(
            "No model_ids provided",
            "model_ids must be a non-empty list of fitted model IDs",
            "Use list_registered_models to see available model IDs",
        )

    summary_rows = []

    for mid in model_ids:
        row: dict = {"model_id": mid}

        # ----------------------------------------------------------------
        # Extract outputs (use cache when available)
        # ----------------------------------------------------------------
        try:
            cached = ctx.lifespan_context.results.get(mid)
            if cached is not None:
                _, coefficients, stats = cached
            else:
                wf_fit = ctx.lifespan_context.models.get(mid)
                outputs, coefficients, stats = wf_fit.extract_outputs()
                ctx.lifespan_context.results.store(mid, outputs, coefficients, stats)
        except Exception as exc:
            row.update(
                {
                    "n_predictors": None,
                    "max_p_value": None,
                    "max_vif": None,
                    "train_rmse": None,
                    "test_rmse": None,
                    "train_r2": None,
                    "test_r2": None,
                    "r2_gap": None,
                    "rmse_ratio": None,
                    "passes_all": False,
                    "failure_reasons": f"extraction error: {exc}",
                }
            )
            summary_rows.append(row)
            continue

        # ----------------------------------------------------------------
        # Coefficient diagnostics
        # ----------------------------------------------------------------
        coef_pass = True
        coef_reasons = []

        if coefficients is not None and not coefficients.empty:
            n_predictors = (
                int(coefficients["variable"].notna().sum())
                if "variable" in coefficients.columns
                else len(coefficients)
            )
            row["n_predictors"] = n_predictors

            if require_all_significant and "p_value" in coefficients.columns:
                p_rows = coefficients[coefficients["p_value"].notna()]
                max_p = float(p_rows["p_value"].max()) if not p_rows.empty else float("nan")
                row["max_p_value"] = round(max_p, 6) if not pd.isna(max_p) else None
                p_fails = int((p_rows["p_value"] > p_value_max).sum())
                if p_fails:
                    coef_pass = False
                    coef_reasons.append(f"{p_fails} insig p-value(s)")
            else:
                row["max_p_value"] = None

            if "vif" in coefficients.columns:
                # exclude Intercept from VIF check
                pred_coefs = (
                    coefficients[
                        coefficients.get("variable", coefficients.index).astype(str) != "Intercept"
                    ]
                    if "variable" in coefficients.columns
                    else coefficients
                )
                vif_rows = pred_coefs[pred_coefs["vif"].notna()]
                max_vif = float(vif_rows["vif"].max()) if not vif_rows.empty else float("nan")
                row["max_vif"] = round(max_vif, 4) if not pd.isna(max_vif) else None
                vif_fails = int((vif_rows["vif"] > vif_max).sum())
                if vif_fails:
                    coef_pass = False
                    coef_reasons.append(f"{vif_fails} high VIF(s)")
            else:
                row["max_vif"] = None
        else:
            row.update({"n_predictors": None, "max_p_value": None, "max_vif": None})

        # ----------------------------------------------------------------
        # Stats diagnostics (train and test)
        # ----------------------------------------------------------------
        train_rmse = train_r2 = test_rmse = test_r2 = float("nan")

        if stats is not None and not stats.empty:
            for spl, metric_name in [
                ("train", "rmse"),
                ("train", "r_squared"),
                ("test", "rmse"),
                ("test", "r_squared"),
            ]:
                if (
                    "split" in stats.columns
                    and "metric" in stats.columns
                    and "value" in stats.columns
                ):
                    sub = stats[(stats["split"] == spl) & (stats["metric"] == metric_name)]
                    if not sub.empty:
                        val = float(sub["value"].iloc[0])
                        if spl == "train" and metric_name == "rmse":
                            train_rmse = val
                        elif spl == "train" and metric_name == "r_squared":
                            train_r2 = val
                        elif spl == "test" and metric_name == "rmse":
                            test_rmse = val
                        elif spl == "test" and metric_name == "r_squared":
                            test_r2 = val

        row["train_rmse"] = round(train_rmse, 6) if not pd.isna(train_rmse) else None
        row["test_rmse"] = round(test_rmse, 6) if not pd.isna(test_rmse) else None
        row["train_r2"] = round(train_r2, 6) if not pd.isna(train_r2) else None
        row["test_r2"] = round(test_r2, 6) if not pd.isna(test_r2) else None

        # R² gap and RMSE ratio
        r2_gap = (
            (train_r2 - test_r2)
            if (not pd.isna(train_r2) and not pd.isna(test_r2))
            else float("nan")
        )
        rmse_ratio = (
            (test_rmse / train_rmse)
            if (not pd.isna(test_rmse) and not pd.isna(train_rmse) and train_rmse != 0)
            else float("nan")
        )
        row["r2_gap"] = round(r2_gap, 6) if not pd.isna(r2_gap) else None
        row["rmse_ratio"] = round(rmse_ratio, 4) if not pd.isna(rmse_ratio) else None

        # ----------------------------------------------------------------
        # Apply performance thresholds
        # ----------------------------------------------------------------
        stat_pass = True
        stat_reasons: list[str] = []

        # Use the requested split's RMSE/R² for threshold checks
        split_rmse = test_rmse if split == "test" else train_rmse
        split_r2 = test_r2 if split == "test" else train_r2

        if max_rmse is not None and not pd.isna(split_rmse):
            if split_rmse > max_rmse:
                stat_pass = False
                stat_reasons.append(f"rmse={split_rmse:.4f} > {max_rmse}")

        if min_r_squared is not None and not pd.isna(split_r2):
            if split_r2 < min_r_squared:
                stat_pass = False
                stat_reasons.append(f"r2={split_r2:.4f} < {min_r_squared}")

        # ----------------------------------------------------------------
        # Overfit guard
        # ----------------------------------------------------------------
        overfit_pass = True
        overfit_reasons: list[str] = []
        if not pd.isna(r2_gap) and r2_gap > max_overfit_r2_gap:
            overfit_pass = False
            overfit_reasons.append(f"r2_gap={r2_gap:.4f} > {max_overfit_r2_gap}")

        # ----------------------------------------------------------------
        # Combine
        # ----------------------------------------------------------------
        passes_all = coef_pass and stat_pass and overfit_pass
        all_reasons = coef_reasons + stat_reasons + overfit_reasons
        row["passes_all"] = passes_all
        row["failure_reasons"] = ", ".join(all_reasons) if all_reasons else "all pass"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # ----------------------------------------------------------------
    # Rank passing models
    # ----------------------------------------------------------------
    passing_df = summary_df[summary_df["passes_all"]].copy()
    rank_col = f"test_{rank_by}" if f"test_{rank_by}" in summary_df.columns else rank_by
    # fall back to test_rmse
    if rank_col not in passing_df.columns:
        rank_col = "test_rmse"
    ascending_rank = rank_col not in ("test_r2", "train_r2", "r_squared")
    if rank_col in passing_df.columns:
        passing_df = passing_df.sort_values(rank_col, ascending=ascending_rank, na_position="last")
        passing_df.insert(0, "rank", range(1, len(passing_df) + 1))

    n_pass = int(summary_df["passes_all"].sum())
    n_total = len(summary_df)

    parts = [
        "### Filter Models Combined",
        f"- **Models evaluated**: {n_total}",
        f"- **Passing all criteria**: {n_pass} of {n_total}",
        f"- **p-value threshold**: {p_value_max}",
        f"- **VIF threshold**: {vif_max}",
        f"- **Max overfit R² gap**: {max_overfit_r2_gap}",
        f"- **Split for thresholds**: {split}",
        "",
        dataframe_to_markdown(summary_df, max_rows=100, title="All Models — Criteria Summary"),
    ]

    if not passing_df.empty:
        parts.extend(
            [
                "",
                dataframe_to_markdown(passing_df, max_rows=50, title="Passing Models (ranked)"),
            ]
        )
        best_id = passing_df["model_id"].iloc[0]
        best_val = passing_df[rank_col].iloc[0] if rank_col in passing_df.columns else None
        best_str = f"{rank_col}={best_val:.4f}" if isinstance(best_val, float) else ""
        parts.append(f"\n**Best passing model**: `{best_id}` {best_str}".rstrip())
    else:
        parts.append("\nNo models passed all criteria. Review failure_reasons column above.")

    return "\n".join(parts)


# ===========================================================================
# model_selection_report
# ===========================================================================


@mcp.tool()
@handle_tool_error
def model_selection_report(
    ctx: Context,
    model_ids: list[str],
    p_value_max: float = 0.05,
    vif_max: float = 20.0,
    top_n: int = 5,
) -> str:
    """Generate a comprehensive model selection report.

    Builds a ranked comparison table for all supplied models covering
    train/test metrics, coefficient diagnostics, and overfit indicators.
    Each model receives a PASS/FAIL verdict based on ``p_value_max`` and
    ``vif_max`` (every coefficient must pass both criteria).  A detailed
    coefficient table is shown for the top ``top_n`` passing models and
    the report closes with a RECOMMENDATION naming the single best passing
    model.

    Parameters
    ----------
    model_ids : list[str]
        List of fitted model IDs to include in the report.
    p_value_max : float
        Maximum p-value threshold applied to all predictors (default 0.05).
    vif_max : float
        Maximum VIF threshold applied to all predictors (default 20.0).
    top_n : int
        Number of passing models for which full coefficient tables are
        shown (default 5).

    Returns
    -------
    str
        Multi-section markdown report: ranked summary table, per-model
        coefficient details for top passing models, and a recommendation.
    """
    if not model_ids:
        raise MCPToolError(
            "No model_ids provided",
            "model_ids must be a non-empty list of fitted model IDs",
            "Use list_registered_models to see available model IDs",
        )

    report_rows = []
    coef_store: dict[str, pd.DataFrame] = {}

    for mid in model_ids:
        row: dict = {"model_id": mid}

        try:
            cached = ctx.lifespan_context.results.get(mid)
            if cached is not None:
                _, coefficients, stats = cached
            else:
                wf_fit = ctx.lifespan_context.models.get(mid)
                outputs, coefficients, stats = wf_fit.extract_outputs()
                ctx.lifespan_context.results.store(mid, outputs, coefficients, stats)
        except Exception as exc:
            row.update(
                {
                    "rank": None,
                    "train_rmse": None,
                    "test_rmse": None,
                    "train_r2": None,
                    "test_r2": None,
                    "max_p_value": None,
                    "max_vif": None,
                    "n_predictors": None,
                    "r2_gap": None,
                    "rmse_ratio": None,
                    "verdict": "FAIL",
                    "reason": f"extraction error: {exc}",
                }
            )
            report_rows.append(row)
            continue

        # ----------------------------------------------------------------
        # Stats (train + test)
        # ----------------------------------------------------------------
        train_rmse = train_r2 = test_rmse = test_r2 = float("nan")

        if stats is not None and not stats.empty and "split" in stats.columns:
            for spl, metric_name in [
                ("train", "rmse"),
                ("train", "r_squared"),
                ("test", "rmse"),
                ("test", "r_squared"),
            ]:
                sub = stats[(stats["split"] == spl) & (stats["metric"] == metric_name)]
                if not sub.empty:
                    val = float(sub["value"].iloc[0])
                    if spl == "train" and metric_name == "rmse":
                        train_rmse = val
                    elif spl == "train" and metric_name == "r_squared":
                        train_r2 = val
                    elif spl == "test" and metric_name == "rmse":
                        test_rmse = val
                    elif spl == "test" and metric_name == "r_squared":
                        test_r2 = val

        row["train_rmse"] = round(train_rmse, 6) if not pd.isna(train_rmse) else None
        row["test_rmse"] = round(test_rmse, 6) if not pd.isna(test_rmse) else None
        row["train_r2"] = round(train_r2, 6) if not pd.isna(train_r2) else None
        row["test_r2"] = round(test_r2, 6) if not pd.isna(test_r2) else None

        r2_gap = (
            (train_r2 - test_r2)
            if (not pd.isna(train_r2) and not pd.isna(test_r2))
            else float("nan")
        )
        rmse_ratio = (
            (test_rmse / train_rmse)
            if (not pd.isna(test_rmse) and not pd.isna(train_rmse) and train_rmse != 0)
            else float("nan")
        )
        row["r2_gap"] = round(r2_gap, 6) if not pd.isna(r2_gap) else None
        row["rmse_ratio"] = round(rmse_ratio, 4) if not pd.isna(rmse_ratio) else None

        # ----------------------------------------------------------------
        # Coefficient diagnostics
        # ----------------------------------------------------------------
        coef_pass = True
        coef_reasons: list[str] = []

        if coefficients is not None and not coefficients.empty:
            n_predictors = (
                int(coefficients["variable"].notna().sum())
                if "variable" in coefficients.columns
                else len(coefficients)
            )
            row["n_predictors"] = n_predictors

            if "p_value" in coefficients.columns:
                p_rows = coefficients[coefficients["p_value"].notna()]
                max_p = float(p_rows["p_value"].max()) if not p_rows.empty else float("nan")
                row["max_p_value"] = round(max_p, 6) if not pd.isna(max_p) else None
                p_fails = int((p_rows["p_value"] > p_value_max).sum())
                if p_fails:
                    coef_pass = False
                    coef_reasons.append(f"{p_fails} insig p-value(s)")
            else:
                row["max_p_value"] = None

            if "vif" in coefficients.columns:
                pred_coefs = (
                    coefficients[coefficients["variable"].astype(str) != "Intercept"]
                    if "variable" in coefficients.columns
                    else coefficients
                )
                vif_rows = pred_coefs[pred_coefs["vif"].notna()]
                max_vif = float(vif_rows["vif"].max()) if not vif_rows.empty else float("nan")
                row["max_vif"] = round(max_vif, 4) if not pd.isna(max_vif) else None
                vif_fails = int((vif_rows["vif"] > vif_max).sum())
                if vif_fails:
                    coef_pass = False
                    coef_reasons.append(f"{vif_fails} high VIF(s)")
            else:
                row["max_vif"] = None

            coef_store[mid] = coefficients.copy()
        else:
            row.update({"n_predictors": None, "max_p_value": None, "max_vif": None})

        row["verdict"] = "PASS" if coef_pass else "FAIL"
        row["reason"] = ", ".join(coef_reasons) if coef_reasons else "all pass"
        report_rows.append(row)

    report_df = pd.DataFrame(report_rows)

    # ----------------------------------------------------------------
    # Rank all models by test_rmse (lower is better)
    # ----------------------------------------------------------------
    rank_col = "test_rmse"
    if rank_col in report_df.columns:
        report_df = report_df.sort_values(rank_col, ascending=True, na_position="last")
    report_df.insert(0, "rank", range(1, len(report_df) + 1))

    passing_ids = report_df[report_df["verdict"] == "PASS"]["model_id"].tolist()

    # ----------------------------------------------------------------
    # Build output sections
    # ----------------------------------------------------------------
    col_order = [
        "rank",
        "model_id",
        "train_rmse",
        "test_rmse",
        "train_r2",
        "test_r2",
        "max_p_value",
        "max_vif",
        "n_predictors",
        "r2_gap",
        "rmse_ratio",
        "verdict",
        "reason",
    ]
    display_report_cols = [c for c in col_order if c in report_df.columns]

    parts = [
        "### Model Selection Report",
        f"- **Models evaluated**: {len(report_df)}",
        f"- **p-value threshold**: {p_value_max}",
        f"- **VIF threshold**: {vif_max}",
        f"- **Passing models**: {len(passing_ids)} of {len(report_df)}",
        "",
        dataframe_to_markdown(
            report_df[display_report_cols], max_rows=100, title="Ranked Model Summary"
        ),
    ]

    # ----------------------------------------------------------------
    # Coefficient detail for top-N passing models
    # ----------------------------------------------------------------
    top_passing = passing_ids[:top_n]
    if top_passing:
        parts.extend(["", f"### Coefficient Detail — Top {len(top_passing)} Passing Model(s)"])
        coef_display_cols = [
            "variable",
            "coefficient",
            "std_error",
            "p_value",
            "ci_0.025",
            "ci_0.975",
            "vif",
        ]
        for pid in top_passing:
            coef_df = coef_store.get(pid)
            if coef_df is None or coef_df.empty:
                parts.append(f"\n**{pid}**: no coefficient data available")
                continue
            avail = [c for c in coef_display_cols if c in coef_df.columns]
            parts.extend(
                [
                    "",
                    dataframe_to_markdown(
                        coef_df[avail], max_rows=50, title=f"Coefficients: {pid}"
                    ),
                ]
            )

    # ----------------------------------------------------------------
    # Recommendation
    # ----------------------------------------------------------------
    parts.append("\n### RECOMMENDATION")
    if passing_ids:
        best = passing_ids[0]
        best_row = report_df[report_df["model_id"] == best].iloc[0]
        test_rmse_val = best_row.get("test_rmse")
        test_r2_val = best_row.get("test_r2")
        detail_parts = []
        if test_rmse_val is not None and not pd.isna(test_rmse_val):
            detail_parts.append(f"test RMSE={test_rmse_val:.4f}")
        if test_r2_val is not None and not pd.isna(test_r2_val):
            detail_parts.append(f"test R²={test_r2_val:.4f}")
        detail_str = f" ({', '.join(detail_parts)})" if detail_parts else ""
        parts.append(
            f"**Best model**: `{best}`{detail_str}\n\n"
            f"This model passes all coefficient criteria (all p-values <= {p_value_max}, "
            f"all VIFs <= {vif_max}) and has the lowest test RMSE among qualifying models."
        )
    else:
        parts.append(
            f"**No model passed all criteria** (p_value_max={p_value_max}, vif_max={vif_max}).\n\n"
            "Consider relaxing the thresholds, removing high-VIF predictors, or exploring "
            "different feature sets. Use `filter_coefficients` to investigate specific models."
        )

    return "\n".join(parts)


# ===========================================================================
# generate_recipe_grid_tool
# ===========================================================================


# Registered under the name the server instructions advertise (F-8); the
# Python function keeps its ``_tool`` suffix so it does not shadow the
# py_workflowsets.generate_recipe_grid helper it wraps.
@mcp.tool(name="generate_recipe_grid")
@handle_tool_error
def generate_recipe_grid_tool(
    ctx: Context,
    formulas: list[str],
    step_options: list[dict],
) -> str:
    """Generate a grid of recipes from step option combinations.

    Creates all combinations of recipe steps crossed with formulas.
    Each step_option group defines alternatives for one preprocessing
    concern (e.g., different normalization approaches).

    Parameters
    ----------
    formulas : list[str]
        R-style formulas to cross with step combinations.
    step_options : list[dict]
        Step option groups. Each dict has:
        - "name": str -- group name (e.g., "normalization")
        - "alternatives": list[list[dict]] -- list of step-list alternatives.
          Each inner list is one alternative set of steps.
          Each step dict has: {"step": "step_normalize", "columns": [...], "params": {...}}
    """
    if not formulas:
        raise MCPToolError(
            "No formulas provided",
            "formulas must be a non-empty list of R-style formula strings",
            "Example: ['y ~ x1 + x2', 'y ~ .']",
        )

    if not step_options:
        raise MCPToolError(
            "No step_options provided",
            "step_options must be a non-empty list of step option group dicts",
            "Example: [{'name': 'normalize', 'alternatives': [[{'step': 'step_normalize', 'columns': ['x1']}]]}]",
        )

    # Validate step_options structure
    for i, group in enumerate(step_options):
        if not isinstance(group, dict):
            raise MCPToolError(
                f"step_options[{i}] must be a dict",
                f"Got: {type(group).__name__}",
                "Each group needs 'name' and 'alternatives' keys",
            )
        if "name" not in group:
            raise MCPToolError(
                f"step_options[{i}] missing 'name' key",
                f"Got keys: {list(group.keys())}",
                "Each group must have a 'name' key (e.g., 'normalization')",
            )
        if "alternatives" not in group:
            raise MCPToolError(
                f"step_options[{i}] missing 'alternatives' key",
                f"Got keys: {list(group.keys())}",
                "Each group must have an 'alternatives' key with a list of step-list alternatives",
            )

    # Build step groups from the step_options dicts
    from itertools import product as iter_product

    group_names = []
    group_alternatives = []

    for group in step_options:
        group_names.append(group["name"])
        alts = group["alternatives"]
        if not isinstance(alts, list) or len(alts) == 0:
            raise MCPToolError(
                f"Group '{group['name']}' has no alternatives",
                "Each group must have at least one alternative step list",
                "Example: 'alternatives': [[{'step': 'step_normalize', 'columns': ['x1']}]]",
            )
        group_alternatives.append(alts)

    # Calculate total combinations
    n_step_combos = 1
    for alts in group_alternatives:
        n_step_combos *= len(alts)
    n_total = len(formulas) * n_step_combos

    # Generate all step combinations (cross product)
    all_combos = list(iter_product(*group_alternatives))

    # Build recipe_steps: each combo flattened into a single step list
    # This is the format from_cross_workflowset expects for its recipe_steps param
    import json

    recipe_steps_list: list[list[dict]] = []
    for combo in all_combos:
        flat_steps: list[dict] = []
        for alt in combo:
            if isinstance(alt, list):
                flat_steps.extend(alt)
            elif isinstance(alt, dict):
                flat_steps.append(alt)
        recipe_steps_list.append(flat_steps)

    # Build description of first few combinations
    combo_descriptions = []
    for combo in all_combos[:5]:
        for formula in formulas[:2]:
            desc_parts = []
            for gname, alt in zip(group_names, combo):
                step_names = [s.get("step", "?") for s in alt] if isinstance(alt, list) else ["?"]
                desc_parts.append(f"{gname}=[{','.join(step_names)}]")
            combo_descriptions.append(
                {
                    "formula": formula[:40],
                    "steps": " | ".join(desc_parts),
                }
            )

    combo_df = pd.DataFrame(combo_descriptions) if combo_descriptions else pd.DataFrame()

    # Build breakdown
    breakdown_rows = []
    for gname, alts in zip(group_names, group_alternatives):
        alt_summaries = []
        for alt in alts:
            if isinstance(alt, list):
                alt_summaries.append(", ".join(s.get("step", "?") for s in alt))
            else:
                alt_summaries.append(str(alt))
        breakdown_rows.append(
            {
                "group": gname,
                "n_alternatives": len(alts),
                "options": " | ".join(alt_summaries[:3])
                + ("..." if len(alt_summaries) > 3 else ""),
            }
        )

    breakdown_df = pd.DataFrame(breakdown_rows)

    parts = [
        f"### Recipe Grid Generated",
        f"- **Formulas**: {len(formulas)}",
        f"- **Step groups**: {len(group_names)}",
        f"- **Step combinations**: {n_step_combos}",
        f"- **Total recipes**: {n_total}",
        "",
        dataframe_to_markdown(breakdown_df, title="Step Option Groups"),
    ]

    if combo_df is not None and not combo_df.empty:
        parts.extend(
            [
                "",
                dataframe_to_markdown(
                    combo_df, title=f"Example Combinations (first {len(combo_descriptions)})"
                ),
            ]
        )

    parts.extend(
        [
            "",
            "### recipe_steps (ready for from_cross_workflowset)",
            "```json",
            json.dumps(recipe_steps_list, indent=2),
            "```",
            "",
            "**Next step**: Pass the `recipe_steps` JSON above directly to `from_cross_workflowset`",
        ]
    )

    return "\n".join(parts)
