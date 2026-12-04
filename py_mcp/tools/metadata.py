"""
Metadata tools - stateless queries about available models, engines, steps, and metrics.

These tools query py-tidymodels registries and classes directly.
They require no server state (no ctx parameter).
"""

import logging
from typing import Literal

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp
from py_skills_ai import list_items, load_skill

logger = logging.getLogger("py_mcp.tools.metadata")


# ---------------------------------------------------------------------------
# Constants (imported from _model_constants to avoid circular imports)
# ---------------------------------------------------------------------------

from py_mcp.tools._model_constants import (  # noqa: E402
    MODEL_CATEGORIES,
    MODEL_DESCRIPTIONS,
    METRIC_INFO,
    STEP_CATEGORIES,
    CONFORMAL_METHODS,
    FORECAST_FREQUENCIES,
    FEATURE_SELECTION_STEPS,
    AUTOML_PRESETS,
    _get_engine_registry,
    _get_engines_for_model,
)


def _get_all_model_types() -> list[str]:
    """Return sorted list of all model types from ENGINE_REGISTRY + known extras."""
    registry = _get_engine_registry()
    types = set(k[0] for k in registry)
    # Add models that may not be in the registry (e.g., causal_forest with optional deps)
    for models in MODEL_CATEGORIES.values():
        types.update(models)
    return sorted(types)


def _validate_category(category: str, valid: dict, entity: str):
    """Raise MCPToolError if category is invalid."""
    if category not in valid:
        valid_str = ", ".join(sorted(valid.keys()))
        tool_names = {
            "model": "list_models",
            "step": "list_recipe_steps",
            "metric": "list_metrics",
            "feature_selection": "list_feature_selection_steps",
        }
        tool_name = tool_names.get(entity, f"list_{entity}s")
        raise MCPToolError(
            f"Unknown {entity} category: '{category}'",
            f"Valid categories: {valid_str}",
            f"Use {tool_name}() with no category to see all",
        )


# ---------------------------------------------------------------------------
# Tool 1: list_models
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_models(
    category: (
        Literal[
            "baseline",
            "linear",
            "tree",
            "boosting",
            "svm",
            "instance",
            "timeseries",
            "hybrid",
            "panel",
            "recursive",
            "special",
            "bayesian",
            "causal",
            "classification",
            "deprecated",
        ]
        | None
    ) = None,
    include_engines: bool = False,
    include_params: bool = False,
) -> str:
    """List available py-tidymodels model types, optionally filtered by category.

    Categories: baseline, linear, tree, boosting, svm, instance, timeseries,
    hybrid, panel, recursive, special, bayesian, causal, classification, deprecated.

    Args:
        category: Filter to a specific category (e.g., "timeseries", "boosting").
                  None returns all models.
        include_engines: If True, show available engines for each model.
        include_params: If True, show default hyperparameters for each model.
    """
    if category is not None:
        _validate_category(category, MODEL_CATEGORIES, "model")
        categories_to_show = {category: MODEL_CATEGORIES[category]}
    else:
        categories_to_show = MODEL_CATEGORIES

    lines = ["# Available Models\n"]

    for cat, model_types in categories_to_show.items():
        lines.append(f"## {cat.title()}\n")

        if include_engines or include_params:
            # Detailed table
            header = "| Model | Description | "
            sep = "|-------|-------------|"
            if include_engines:
                header += "Engines |"
                sep += "---------|"
            if include_params:
                header += " Default Args |"
                sep += "--------------|"
            lines.append(header)
            lines.append(sep)

            for mt in model_types:
                desc = MODEL_DESCRIPTIONS.get(mt, "")
                row = f"| `{mt}` | {desc} |"
                if include_engines:
                    engines = _get_engines_for_model(mt)
                    row += f" {', '.join(engines) if engines else 'n/a'} |"
                if include_params:
                    args = _get_default_args(mt)
                    row += f" {args} |"
                lines.append(row)
        else:
            # Compact table
            lines.append("| Model | Description |")
            lines.append("|-------|-------------|")
            for mt in model_types:
                desc = MODEL_DESCRIPTIONS.get(mt, "")
                lines.append(f"| `{mt}` | {desc} |")

        lines.append("")

    total = sum(len(v) for v in categories_to_show.values())
    lines.append(f"**Total: {total} models across {len(categories_to_show)} categories**")
    return "\n".join(lines)


def _get_default_args(model_type: str) -> str:
    """Try to get default args for a model type without heavy imports."""
    try:
        import importlib

        mod = importlib.import_module(f"py_parsnip.models.{model_type}")
        func = getattr(mod, model_type, None)
        if func is not None:
            spec = func()
            args = dict(spec.args) if spec.args else {}
            if args:
                return ", ".join(f"{k}={v}" for k, v in args.items())
            return "(none)"
    except Exception:
        logger.debug("Error getting default args for model %s", model_type, exc_info=True)
    return "n/a"


# ---------------------------------------------------------------------------
# Tool 2: get_model_info
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def get_model_info(model_type: str) -> str:
    """Get detailed information about a specific model type.

    Args:
        model_type: The model type to query (e.g., "linear_reg", "boost_tree").
    """
    # Validate model_type exists
    all_types = _get_all_model_types()
    if model_type not in all_types:
        raise MCPToolError(
            f"Unknown model type: '{model_type}'",
            f"There are {len(all_types)} available model types",
            "Use list_models to see all available model types",
        )

    lines = [f"# {model_type}\n"]

    # Description
    desc = MODEL_DESCRIPTIONS.get(model_type, "No description available")
    lines.append(f"**Description:** {desc}\n")

    # Category
    for cat, models in MODEL_CATEGORIES.items():
        if model_type in models:
            lines.append(f"**Category:** {cat}\n")
            break

    # Engines
    engines = _get_engines_for_model(model_type)
    if engines:
        lines.append("## Engines\n")
        lines.append("| Engine | Module |")
        lines.append("|--------|--------|")
        registry = _get_engine_registry()
        for eng in engines:
            cls = registry.get((model_type, eng))
            module = cls.__module__ if cls else "n/a"
            lines.append(f"| `{eng}` | `{module}` |")
        lines.append("")
    else:
        lines.append(
            "**Engines:** Not registered in ENGINE_REGISTRY (may require optional dependencies)\n"
        )

    # Default parameters
    try:
        import importlib

        mod = importlib.import_module(f"py_parsnip.models.{model_type}")
        func = getattr(mod, model_type, None)
        if func is not None:
            spec = func()
            lines.append("## Default Configuration\n")
            lines.append(f"- **engine:** `{spec.engine}`")
            lines.append(f"- **mode:** `{spec.mode}`")
            args = dict(spec.args) if spec.args else {}
            if args:
                lines.append("- **default args:**")
                for k, v in args.items():
                    lines.append(f"  - `{k}`: `{v}`")
            lines.append("")
    except Exception:
        logger.debug("Error getting default config for model %s", model_type, exc_info=True)

    # Default recipe steps + starter sets (additive, py_workflows.default_recipes)
    try:
        from py_workflows.default_recipes import (
            STARTER_MODEL_SETS,
            describe_default_recipe_steps,
            get_recipe_family,
        )

        lines.append("## Default Recipe\n")
        lines.append(f"- **preprocessing family:** `{get_recipe_family(model_type)}`")
        lines.append("- **steps:**")
        for step in describe_default_recipe_steps(model_type):
            lines.append(f"  - `{step}`")
        lines.append(
            "- Build it with: "
            f"`get_default_recipe('{model_type}', data, formula)` "
            "(from `py_workflows.default_recipes`)"
        )
        lines.append("")

        member_sets = [name for name, models in STARTER_MODEL_SETS.items() if model_type in models]
        if member_sets:
            lines.append("## Starter Sets\n")
            lines.append(f"Included in: {', '.join(f'`{s}`' for s in member_sets)}")
            lines.append("")
    except Exception:
        logger.debug("Error getting default recipe info for model %s", model_type, exc_info=True)

    # Usage example
    engine_str = f'.set_engine("{engines[0]}")' if engines else ""
    lines.append("## Example Usage\n")
    lines.append("```python")
    lines.append(f"from py_parsnip.models.{model_type} import {model_type}")
    lines.append(f"spec = {model_type}(){engine_str}")
    lines.append("```")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 3: list_engines
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_engines(model_type: str = None) -> str:
    """List available engine backends, optionally filtered to a specific model type.

    Args:
        model_type: If provided, only show engines for this model type.
                    None returns all engines.
    """
    registry = _get_engine_registry()

    if model_type is not None:
        all_types = _get_all_model_types()
        if model_type not in all_types:
            raise MCPToolError(
                f"Unknown model type: '{model_type}'",
                f"There are {len(all_types)} available model types",
                "Use list_models to see all available model types",
            )
        entries = {k: v for k, v in registry.items() if k[0] == model_type}
        title = f"# Engines for `{model_type}`\n"
    else:
        entries = registry
        title = "# All Registered Engines\n"

    lines = [title]

    if not entries:
        lines.append(f"No engines registered for `{model_type}` in ENGINE_REGISTRY.")
        lines.append("This model may require optional dependencies.")
        return "\n".join(lines)

    # Group by engine name
    engine_models: dict[str, list[str]] = {}
    for (mt, eng), cls in sorted(entries.items()):
        engine_models.setdefault(eng, []).append(mt)

    lines.append("| Engine | Models | Module |")
    lines.append("|--------|--------|--------|")

    for eng in sorted(engine_models.keys()):
        models = sorted(engine_models[eng])
        # Get module from first entry
        first_key = (models[0], eng)
        cls = entries.get(first_key)
        module = cls.__module__ if cls else "n/a"
        models_str = ", ".join(f"`{m}`" for m in models)
        lines.append(f"| `{eng}` | {models_str} | `{module}` |")

    lines.append(
        f"\n**Total: {len(engine_models)} unique engines, {len(entries)} engine-model registrations**"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 4: list_recipe_steps
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_recipe_steps(
    category: (
        Literal[
            "imputation",
            "normalization",
            "encoding",
            "feature_engineering",
            "discretization",
            "filtering",
            "filter_supervised",
            "selection",
            "ensemble_selection",
            "timeseries",
            "financial",
            "row_ops",
        ]
        | None
    ) = None,
) -> str:
    """List available recipe preprocessing steps, optionally filtered by category.

    Categories: imputation, normalization, encoding, feature_engineering,
    discretization, filtering, filter_supervised, selection,
    ensemble_selection, timeseries, financial, row_ops.

    Args:
        category: Filter to a specific category. None returns all steps.
    """
    if category is not None:
        _validate_category(category, STEP_CATEGORIES, "step")
        categories_to_show = {category: STEP_CATEGORIES[category]}
    else:
        categories_to_show = STEP_CATEGORIES

    lines = ["# Recipe Preprocessing Steps\n"]

    for cat, steps in categories_to_show.items():
        lines.append(f"## {cat.replace('_', ' ').title()}\n")
        lines.append("| Step | Description |")
        lines.append("|------|-------------|")
        for method_name, desc in steps:
            lines.append(f"| `{method_name}` | {desc} |")
        lines.append("")

    total = sum(len(v) for v in categories_to_show.values())
    lines.append(f"**Total: {total} steps across {len(categories_to_show)} categories**\n")
    lines.append("Steps are called as methods on a Recipe object:")
    lines.append("```python")
    lines.append('rec = Recipe(df, "y ~ x1 + x2")')
    lines.append('rec = rec.step_normalize(["x1", "x2"]).step_lag(["x1"], lags=[1, 7])')
    lines.append("```")

    return "\n".join(lines)


def _class_to_method(class_name: str) -> str:
    """Convert StepNormalize -> step_normalize."""
    result = []
    for i, ch in enumerate(class_name):
        if ch.isupper():
            if i > 0:
                result.append("_")
            result.append(ch.lower())
        else:
            result.append(ch)
    return "".join(result)


# ---------------------------------------------------------------------------
# Tool 5: list_metrics
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_metrics(
    category: (
        Literal[
            "regression",
            "classification",
            "probabilistic",
            "information_criteria",
            "diagnostic",
        ]
        | None
    ) = None,
) -> str:
    """List available evaluation metrics, optionally filtered by category.

    Categories: regression, classification, probabilistic,
    information_criteria, diagnostic.

    Args:
        category: Filter to a specific category. None returns all metrics.
    """
    if category is not None:
        _validate_category(category, METRIC_INFO, "metric")
        categories_to_show = {category: METRIC_INFO[category]}
    else:
        categories_to_show = METRIC_INFO

    lines = ["# Evaluation Metrics\n"]

    for cat, metrics in categories_to_show.items():
        lines.append(f"## {cat.replace('_', ' ').title()}\n")
        lines.append("| Metric | Description |")
        lines.append("|--------|-------------|")
        for name, desc in metrics.items():
            lines.append(f"| `{name}` | {desc} |")
        lines.append("")

    total = sum(len(v) for v in categories_to_show.values())
    lines.append(f"**Total: {total} metrics across {len(categories_to_show)} categories**\n")
    lines.append("Combine metrics with `metric_set()`:")
    lines.append("```python")
    lines.append("from py_yardstick.metrics import rmse, mae, r_squared, metric_set")
    lines.append("metrics = metric_set(rmse, mae, r_squared)")
    lines.append("results = metrics(truth, prediction)")
    lines.append("```")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 6: list_conformal_methods
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_conformal_methods() -> str:
    """List available conformal prediction methods with complexity and tradeoffs.

    Conformal prediction provides distribution-free prediction intervals
    with finite-sample coverage guarantees.
    """
    lines = ["# Conformal Prediction Methods\n"]
    lines.append("| Method | Description | Complexity | Tradeoffs |")
    lines.append("|--------|-------------|------------|-----------|")

    for method, info in CONFORMAL_METHODS.items():
        lines.append(
            f"| `{method}` | {info['description']} | {info['complexity']} | {info['tradeoffs']} |"
        )

    lines.append("")
    lines.append("## Usage\n")
    lines.append("```python")
    lines.append("# On a fitted workflow")
    lines.append('preds = workflow_fit.conformal_predict(new_data, alpha=0.05, method="auto")')
    lines.append("")
    lines.append("# Compare methods across a WorkflowSet")
    lines.append("comparison = workflow_set.compare_conformal(new_data, alpha=0.05)")
    lines.append("```")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 7: list_forecast_frequencies
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_forecast_frequencies() -> str:
    """List supported forecast frequency codes for time series models.

    These codes specify the temporal granularity of forecasts.
    """
    lines = ["# Forecast Frequencies\n"]
    lines.append("| Code | Name | Description | pandas Freq |")
    lines.append("|------|------|-------------|-------------|")

    for code, info in FORECAST_FREQUENCIES.items():
        pf = f"`{info['pandas_freq']}`" if info["pandas_freq"] else "auto"
        lines.append(f"| `{code}` | {info['name']} | {info['description']} | {pf} |")

    lines.append("")
    lines.append("## Usage\n")
    lines.append("```python")
    lines.append("# Forecast 30 steps ahead")
    lines.append("forecast = workflow_fit.forecast(horizon=30)")
    lines.append("```")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 8: list_automl_presets
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_automl_presets() -> str:
    """List available AutoML presets for quick model building.

    Each preset defines a curated set of models, CV strategy, and tuning approach.
    """
    lines = ["# AutoML Presets\n"]

    for name, info in AUTOML_PRESETS.items():
        lines.append(f"## `{name}` - {info['description']}\n")
        lines.append(f"- **Models:** {', '.join(f'`{m}`' for m in info['models'])}")

        # Format engines
        engine_parts = []
        for model, eng in info["engines"].items():
            if isinstance(eng, list):
                engine_parts.append(f"{model}: {', '.join(eng)}")
            else:
                engine_parts.append(f"{model}: {eng}")
        lines.append(f"- **Engines:** {'; '.join(engine_parts)}")

        lines.append(f"- **CV Strategy:** `{info['cv_strategy']}`")
        lines.append(f"- **Tuning:** {info['tuning']}")
        lines.append(f"- **Estimated Time:** {info['estimated_time']}")
        lines.append("")

    lines.append(f"**Total: {len(AUTOML_PRESETS)} presets available**")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 9: list_feature_selection_steps
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def list_feature_selection_steps(
    category: (
        Literal[
            "filter_unsupervised",
            "wrapper_supervised",
            "shap_based",
            "causal",
            "ensemble",
            "genetic",
            "timeseries_selection",
            "statistical_guarantees",
            "advanced",
        ]
        | None
    ) = None,
) -> str:
    """List available feature selection recipe steps, categorized by method type.

    Feature selection steps reduce dimensionality by removing irrelevant or
    redundant features. Steps are categorized by approach: unsupervised filters,
    supervised wrappers, SHAP-based, causal, ensemble, genetic, and advanced.

    Args:
        category: Filter to a specific category. Valid categories:
                  filter_unsupervised, wrapper_supervised, shap_based,
                  causal, ensemble, genetic, timeseries_selection,
                  statistical_guarantees, advanced.
                  None returns all categories.
    """
    if category is not None:
        _validate_category(category, FEATURE_SELECTION_STEPS, "feature_selection")

    categories_to_show = (
        {category: FEATURE_SELECTION_STEPS[category]}
        if category is not None
        else FEATURE_SELECTION_STEPS
    )

    lines = ["# Feature Selection Steps\n"]

    total = 0
    for cat, info in categories_to_show.items():
        cat_title = cat.replace("_", " ").title()
        lines.append(f"## {cat_title}\n")
        lines.append(f"*{info['description']}*\n")
        lines.append("| Step | Description | Supervised | Key Parameters |")
        lines.append("|------|-------------|:----------:|----------------|")

        for step in info["steps"]:
            sup = "Yes" if step["supervised"] else "No"
            lines.append(
                f"| `{step['method']}` | {step['description']} | {sup} | {step['key_params']} |"
            )
            total += 1

        lines.append("")

    lines.append(
        f"**Total: {total} feature selection steps across {len(categories_to_show)} categories**\n"
    )

    lines.append("## Usage Examples\n")
    lines.append("```python")
    lines.append("# Unsupervised filter (no target needed)")
    lines.append('rec = Recipe(df, "y ~ .")')
    lines.append("rec = rec.step_select_corr(threshold=0.9)")
    lines.append("")
    lines.append("# Supervised wrapper (needs outcome)")
    lines.append("rec = rec.step_boruta(outcome='y', max_iter=100)")
    lines.append("")
    lines.append("# SHAP-based selection")
    lines.append("from sklearn.ensemble import RandomForestRegressor")
    lines.append("rec = rec.step_select_shap(outcome='y', model=RandomForestRegressor(), top_n=10)")
    lines.append("```")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 10: get_available_engines
# ---------------------------------------------------------------------------


@mcp.tool()
@handle_tool_error
def get_available_engines(model_type: str) -> str:
    """List available engines for a specific model type with their supported parameters.

    Unlike list_engines which shows a flat table, this tool provides detailed
    information about each engine including supported hyperparameters and defaults.

    Parameters
    ----------
    model_type : str
        Model type to query (e.g., "linear_reg", "boost_tree").

    Returns
    -------
    str
        Markdown with engine details including supported parameters.
    """
    # Validate model_type exists
    all_types = _get_all_model_types()
    if model_type not in all_types:
        raise MCPToolError(
            f"Unknown model type: '{model_type}'",
            f"There are {len(all_types)} available model types",
            "Use list_models to see all available model types",
        )

    # Get engines registered for this model type
    registry = _get_engine_registry()
    entries = {k: v for k, v in registry.items() if k[0] == model_type}

    lines = [f"# Available Engines for `{model_type}`\n"]

    if not entries:
        lines.append(f"No engines registered for `{model_type}` in ENGINE_REGISTRY.")
        lines.append("This model may require optional dependencies.\n")
        lines.append("## Fallback Info\n")
        desc = MODEL_DESCRIPTIONS.get(model_type, "No description available")
        lines.append(f"**Description:** {desc}")
        return "\n".join(lines)

    # Try to import the model function to get default spec args
    default_spec_args = {}
    try:
        import importlib

        mod = importlib.import_module(f"py_parsnip.models.{model_type}")
        func = getattr(mod, model_type, None)
        if func is not None:
            spec = func()
            default_spec_args = dict(spec.args) if spec.args else {}
    except Exception:
        logger.debug("Error getting spec args for model %s", model_type, exc_info=True)

    desc = MODEL_DESCRIPTIONS.get(model_type, "")
    if desc:
        lines.append(f"**Description:** {desc}\n")

    lines.append(f"**Engines:** {len(entries)}\n")

    for (mt, eng_name), engine_cls in sorted(entries.items()):
        lines.append(f"## `{eng_name}`\n")
        lines.append(f"- **Module:** `{engine_cls.__module__}`")

        # Extract param_map from the engine class
        param_map = {}
        try:
            param_map = getattr(engine_cls, "param_map", {}) or {}
        except Exception:
            logger.debug("Error getting param_map for engine %s", eng_name, exc_info=True)

        if param_map:
            lines.append("- **Parameter Mapping** (tidymodels name -> engine name):\n")
            lines.append("| Tidymodels Param | Engine Param |")
            lines.append("|------------------|--------------|")
            for tidy_name, eng_param in sorted(param_map.items()):
                default_val = default_spec_args.get(tidy_name, "")
                default_str = f" (default: `{default_val}`)" if default_val != "" else ""
                lines.append(f"| `{tidy_name}` | `{eng_param}`{default_str} |")
        else:
            # Show default spec args even if no param_map
            if default_spec_args:
                lines.append("- **Default Parameters:**\n")
                lines.append("| Parameter | Default Value |")
                lines.append("|-----------|---------------|")
                for k, v in sorted(default_spec_args.items()):
                    lines.append(f"| `{k}` | `{v}` |")
            else:
                lines.append("- **Parameters:** Uses default engine configuration")

        lines.append("")

    lines.append(f"**Total: {len(entries)} engines for `{model_type}`**")
    return "\n".join(lines)


@mcp.tool(output_schema=None)
@handle_tool_error
def get_engine_capabilities(model_type: str = "", engine: str = "") -> str:
    """Machine-readable engine capabilities as JSON (generated from the live registry).

    Use before choosing a model/engine so an unsupported pairing is caught early.
    Each entry has ``model_type``, ``engine``, ``path`` (``"standard"`` uses
    mold/forge; ``"raw"`` is a time-series engine that needs a date column and
    ``fit_raw``), ``unsupported_params`` (hyperparameters the engine ignores or
    rejects) and ``engine_class``. Only engines whose optional dependencies
    imported successfully appear.

    Parameters
    ----------
    model_type : str, optional
        Restrict to one model type (e.g. ``"boost_tree"``). Empty returns all.
    engine : str, optional
        Restrict to one engine name (e.g. ``"catboost"``).
    """
    import json

    from py_parsnip.engine_capabilities import capability_manifest

    if model_type and model_type not in _get_all_model_types():
        raise MCPToolError(
            f"Unknown model type: '{model_type}'",
            f"There are {len(_get_all_model_types())} available model types",
            "Use list_models to see all available model types",
        )
    rows = capability_manifest(model_type or None, engine or None)
    if not rows:
        raise MCPToolError(
            "No registered engine matches",
            f"model_type='{model_type}', engine='{engine}'",
            "Use list_engines to see registered engines",
        )
    return json.dumps({"count": len(rows), "engines": rows}, indent=2)


@mcp.tool()
@handle_tool_error
def list_skills(name: str = "") -> str:
    """List the seeded skills, workflows, hooks and eval cases in py_skills_ai.

    With no ``name``, return one line per item. With a skill name
    (``vintage_pit_safety`` or ``mcp_host_usage``), return that skill's
    frontmatter and body. Workflows, hooks and evals are listed. This tool
    does not run them.
    """
    if name:
        loaded = load_skill(name)
        return f"# {loaded['name']}\n\n{loaded['frontmatter']}\n\n{loaded['body']}"
    lines = ["### py_skills_ai catalogue", ""]
    items = list_items()
    for item in items:
        lines.append(f"- {item['kind']} `{item['name']}` ({item['path']})")
    lines.append("")
    lines.append(f"{len(items)} items. Pass name to read one skill.")
    return "\n".join(lines)
