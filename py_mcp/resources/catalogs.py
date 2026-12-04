"""
MCP Resources for py-tidymodels catalog data.

These resources expose the same catalog data as the metadata tools, but as
read-only MCP Resources. Resources are application-controlled data that hosts
can pre-load before LLM reasoning begins, providing immediate context without
requiring a tool call.

The corresponding tools in py_mcp/tools/metadata.py are kept intact because
they accept filter parameters (category, model_type, etc.) that resources
do not support. Resources always return the full, unfiltered catalog.
"""

import json
import logging

from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.resources.catalogs")


# ---------------------------------------------------------------------------
# Import constants from metadata module (single source of truth)
# ---------------------------------------------------------------------------

from py_mcp.tools._model_constants import (
    MODEL_CATEGORIES,
    MODEL_DESCRIPTIONS,
    METRIC_INFO,
    STEP_CATEGORIES,
    CONFORMAL_METHODS,
    FORECAST_FREQUENCIES,
    AUTOML_PRESETS,
    _get_engines_for_model,
)

# ---------------------------------------------------------------------------
# Resource 1: models://catalog
# ---------------------------------------------------------------------------


@mcp.resource(
    "models://catalog",
    name="models_catalog",
    description=(
        "Full catalog of all 40 py-tidymodels model types organized by category "
        "(baseline, linear, tree, boosting, svm, instance, timeseries, hybrid, "
        "panel, recursive, special, bayesian, causal, classification). "
        "Each entry includes the model name, description, and available engines."
    ),
    mime_type="application/json",
)
def models_catalog() -> str:
    """Return the complete models catalog as JSON."""
    catalog = {}
    for category, model_types in MODEL_CATEGORIES.items():
        models = []
        for mt in model_types:
            entry = {
                "model_type": mt,
                "description": MODEL_DESCRIPTIONS.get(mt, ""),
            }
            try:
                engines = _get_engines_for_model(mt)
                entry["engines"] = engines
            except Exception:
                entry["engines"] = []
            models.append(entry)
        catalog[category] = models
    return json.dumps(catalog, indent=2)


# ---------------------------------------------------------------------------
# Resource 2: engines://catalog
# ---------------------------------------------------------------------------


@mcp.resource(
    "engines://catalog",
    name="engines_catalog",
    description=(
        "Full catalog of all registered engine backends. Each entry maps an "
        "engine name to the model types it supports and the implementing module. "
        "Use the list_engines tool with model_type parameter for filtered views."
    ),
    mime_type="application/json",
)
def engines_catalog() -> str:
    """Return the complete engines catalog as JSON."""
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    engine_models: dict[str, list[dict]] = {}
    for (model_type, engine_name), cls in sorted(ENGINE_REGISTRY.items()):
        if engine_name not in engine_models:
            engine_models[engine_name] = []
        engine_models[engine_name].append(
            {
                "model_type": model_type,
                "module": cls.__module__,
            }
        )

    return json.dumps(engine_models, indent=2)


# ---------------------------------------------------------------------------
# Resource 3: steps://catalog
# ---------------------------------------------------------------------------


@mcp.resource(
    "steps://catalog",
    name="steps_catalog",
    description=(
        "Full catalog of recipe preprocessing steps organized by category "
        "(imputation, normalization, encoding, feature_engineering, discretization, "
        "filtering, filter_supervised, selection, ensemble_selection, timeseries, "
        "financial, row_ops). Each entry includes the method name and description."
    ),
    mime_type="application/json",
)
def steps_catalog() -> str:
    """Return the complete recipe steps catalog as JSON."""
    catalog = {}
    for category, steps in STEP_CATEGORIES.items():
        catalog[category] = [
            {
                "method": method_name,
                "description": desc,
            }
            for method_name, desc in steps
        ]
    return json.dumps(catalog, indent=2)


# ---------------------------------------------------------------------------
# Resource 4: metrics://catalog
# ---------------------------------------------------------------------------


@mcp.resource(
    "metrics://catalog",
    name="metrics_catalog",
    description=(
        "Full catalog of all 25 evaluation metrics plus 4 diagnostic tests, "
        "organized by category (regression, classification, probabilistic, "
        "information_criteria, diagnostic). Each entry includes the metric "
        "name and description."
    ),
    mime_type="application/json",
)
def metrics_catalog() -> str:
    """Return the complete metrics catalog as JSON."""
    return json.dumps(METRIC_INFO, indent=2)


# ---------------------------------------------------------------------------
# Resource 5: conformal://methods
# ---------------------------------------------------------------------------


@mcp.resource(
    "conformal://methods",
    name="conformal_methods",
    description=(
        "Catalog of 5 conformal prediction methods (split, cv+, jackknife+, "
        "enbpi, auto) with complexity analysis and tradeoff descriptions. "
        "Conformal prediction provides distribution-free prediction intervals "
        "with finite-sample coverage guarantees."
    ),
    mime_type="application/json",
)
def conformal_methods() -> str:
    """Return the conformal methods catalog as JSON."""
    return json.dumps(CONFORMAL_METHODS, indent=2)


# ---------------------------------------------------------------------------
# Resource 6: frequencies://catalog
# ---------------------------------------------------------------------------


@mcp.resource(
    "frequencies://catalog",
    name="frequencies_catalog",
    description=(
        "Catalog of supported forecast frequency codes for time series models "
        "(D=daily, W=weekly, M=monthly, Q=quarterly, Y=yearly, H=hourly, "
        "auto=auto-detect). Each entry includes the pandas frequency alias."
    ),
    mime_type="application/json",
)
def frequencies_catalog() -> str:
    """Return the forecast frequencies catalog as JSON."""
    return json.dumps(FORECAST_FREQUENCIES, indent=2)


# ---------------------------------------------------------------------------
# Resource 7: presets://automl
# ---------------------------------------------------------------------------


@mcp.resource(
    "presets://automl",
    name="automl_presets",
    description=(
        "Catalog of AutoML presets for quick model building (quick, interpretable, "
        "full, ts, boosting). Each preset defines curated models, engines, "
        "CV strategy, tuning approach, and estimated runtime."
    ),
    mime_type="application/json",
)
def automl_presets() -> str:
    """Return the AutoML presets catalog as JSON."""
    return json.dumps(AUTOML_PRESETS, indent=2)
