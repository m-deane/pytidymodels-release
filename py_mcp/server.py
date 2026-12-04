"""
FastMCP server setup with lifespan context for shared state.
"""

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import fastmcp
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware, MiddlewareContext

from py_mcp.config import settings
from py_mcp.rate_limiter import RateLimiter
from py_mcp.registries import DatasetRegistry, ModelRegistry, ResultsRegistry

logger = logging.getLogger("py_mcp")

# Supported fastmcp range. Keep in sync with the ``mcp`` extra in pyproject.toml.
# 3.0.0 is the first release with ``Context.lifespan_context`` while ``@mcp.tool``
# leaves the decorated function directly callable; 4.0.10 is the newest verified.
FASTMCP_MIN_VERSION = (3, 0, 0)
FASTMCP_MAX_VERSION_EXCLUSIVE = (4, 1, 0)


def _parse_version(text: str) -> tuple:
    """Parse the leading numeric release segments of a version string."""
    parts = []
    for piece in text.split(".")[:3]:
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        if not digits:
            break
        parts.append(int(digits))
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def check_fastmcp_version(version: str = None) -> None:
    """Exit with a clear message when the installed fastmcp is unsupported."""
    installed = version if version is not None else getattr(fastmcp, "__version__", "0")
    parsed = _parse_version(str(installed))
    if not (FASTMCP_MIN_VERSION <= parsed < FASTMCP_MAX_VERSION_EXCLUSIVE):
        raise SystemExit(
            f"py_mcp requires fastmcp>=3.0.0,<4.1 (found {installed}). "
            'Install a supported release with: pip install "fastmcp>=3.0.0,<4.1" '
            '(or pip install -e ".[mcp]").'
        )


check_fastmcp_version()


@dataclass
class AppState:
    """Server-level shared state accessible via ctx.lifespan_context in tool handlers.

    Rate limits are enforced for every tool call by ``RateLimitMiddleware``
    (registered on ``mcp`` below); ``rate_limiter`` here is a per-lifespan
    instance kept for tools that want an additional, tool-specific budget.
    """

    datasets: DatasetRegistry
    models: ModelRegistry
    results: ResultsRegistry
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    workflows: dict = field(default_factory=dict)  # {wf_id: Workflow or WorkflowSet}


@asynccontextmanager
async def app_lifespan(app: FastMCP):
    """Initialize registries on startup, clean up on shutdown."""
    logger.info("py-tidymodels MCP server starting...")
    # Read the live settings object (not the import-time binding) so tests and
    # embedding hosts that swap ``py_mcp.config.settings`` are honoured.
    from py_mcp import config as _config

    settings = _config.settings

    state = AppState(
        datasets=DatasetRegistry(
            max_count=settings.max_datasets,
            max_memory_mb=settings.max_dataset_memory_mb,
        ),
        models=ModelRegistry(
            max_count=settings.max_models,
            persist_dir=settings.model_persist_dir or None,
        ),
        results=ResultsRegistry(max_count=settings.max_results),
        rate_limiter=RateLimiter(
            max_calls=settings.rate_limit_max_calls,
            window_seconds=settings.rate_limit_window_seconds,
        ),
    )

    logger.info(
        "Rate limiter initialized: %d calls per %d seconds",
        settings.rate_limit_max_calls,
        settings.rate_limit_window_seconds,
    )

    try:
        yield state
    finally:
        logger.info("py-tidymodels MCP server shutting down...")
        state.datasets.clear()
        state.models.clear()
        state.results.clear()


class RateLimitMiddleware(Middleware):
    """Enforce ``RATE_LIMIT_MAX_CALLS`` per ``RATE_LIMIT_WINDOW_SECONDS`` on tool calls.

    Uses the server run's ``AppState.rate_limiter`` (built in ``app_lifespan``),
    counting calls per (client, tool name). The client is the authenticated
    client id when HTTP auth is on, else the HTTP ``mcp-session-id``, else a
    single local key (stdio serves one client). Over-limit calls fail with a
    ``RATE_LIMITED`` tool error before the tool runs.
    """

    def __init__(self):
        self._fallback = None

    def _limiter_for(self, ctx) -> RateLimiter:
        state = getattr(ctx, "lifespan_context", None) if ctx is not None else None
        limiter = getattr(state, "rate_limiter", None)
        if isinstance(limiter, RateLimiter):
            return limiter
        if self._fallback is None:
            from py_mcp import config

            self._fallback = RateLimiter(
                max_calls=config.settings.rate_limit_max_calls,
                window_seconds=config.settings.rate_limit_window_seconds,
            )
        return self._fallback

    @staticmethod
    def _client_key(ctx) -> str:
        if ctx is None:
            return "local"
        try:
            client_id = ctx.client_id
        except Exception:
            client_id = None
        if client_id:
            return f"client:{client_id}"
        try:
            from fastmcp.server.dependencies import get_http_headers

            session = get_http_headers(include_all=True).get("mcp-session-id")
        except Exception:
            session = None
        return f"session:{session}" if session else "local"

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        ctx = context.fastmcp_context
        limiter = self._limiter_for(ctx)
        tool_name = getattr(context.message, "name", "unknown")
        if not limiter.check(tool_name, client_id=self._client_key(ctx)):
            raise ToolError(
                f"RATE_LIMITED: more than {limiter.max_calls} calls to {tool_name} in "
                f"{limiter.window_seconds}s. Wait before retrying, or batch the work "
                "into fewer calls"
            )
        return await call_next(context)


# CORS: HTTP transport only. ``CORS_ORIGINS`` (comma-separated) is applied as a
# Starlette CORSMiddleware by ``py_mcp.__main__.build_http_middleware``.

# Short routing summary sent to every client at initialize. Claude Code truncates
# server instructions at 2,048 characters, so this stays a compact map; the full
# workflow / tool-chain / pitfalls guide lives in the ``guide://usage`` resource
# (py_mcp/resources/guide.py) and the prompts in py_mcp/prompts/workflows.py.
# tests/test_mcp/test_hardening.py enforces the length limit and that every
# backticked name is a registered tool or prompt.
SERVER_INSTRUCTIONS = (
    "py-tidymodels: Python port of R's tidymodels for regression and time-series "
    "forecasting. Read the `guide://usage` resource for full workflows and pitfalls.\n\n"
    "Start: `load_dataset` -> `profile_for_modeling` (detects time_series / panel / "
    "cross_sectional and recommends models, recipe steps and CV).\n"
    "Routing:\n"
    "- Discover: `list_models`, `list_engines`, `get_model_info`, `list_recipe_steps`, "
    "`list_metrics`\n"
    "- Data: `transform_dataset`, `explore_dataset`\n"
    "- Formulas: `generate_formula`, `generate_formula_combinations`\n"
    "- Recipes: `recommend_recipe_steps`, `build_recipe`, `prep_recipe`\n"
    "- One model: `build_and_fit_workflow` -> `evaluate_model`, `extract_outputs`, "
    "`generate_forecast`\n"
    "- Many models: `compare_workflows`, or `from_cross_workflowset` -> "
    "`fit_workflowset` / `fit_workflowset_models` -> `rank_workflowset`, `filter_stats`, "
    "`generate_recipe_grid`\n"
    "- Panel: `fit_nested_workflow`, `fit_workflowset_global`, `forecast_nested`, "
    "`reconcile_forecasts`\n"
    "- Tune: `tune_hyperparameters` (long runs are capped by the server timeout)\n"
    "- Honest estimate of a tuning procedure: `run_nested_tuning` (nested CV)\n"
    "- Uncertainty: `compute_conformal_intervals`\n"
    "- Explain: `explain_with_shap`, `explain_partial_effects`, `sensitivity_run`, "
    "`generate_model_story`; "
    "plots: `get_plot`\n"
    "- Skills catalogue: `list_skills` (read-only; it does not run a workflow)\n"
    "- Validate first: `validate_workflow`; time series: `plan_resamples` (leakage audit)\n\n"
    "Key rules: pass the date column to time-series splits/CV; check `list_engines` "
    "before choosing an engine; step_lag takes lags=[...] (a list); 'y ~ .' excludes "
    "datetime columns. Guided prompts: `quick_comparison`, `full_pipeline`, "
    "`time_series_forecast`, `panel_analysis`."
)


class _AnnotatedFastMCP(FastMCP):
    """FastMCP that attaches the F-26 annotations from ``py_mcp.annotations``.

    Tool modules keep using a plain ``@mcp.tool()``; the hints for each tool
    name come from one table, so they cannot drift per module. An explicit
    ``annotations=`` argument still wins.
    """

    def tool(self, name_or_fn=None, **kwargs):
        from py_mcp.annotations import annotations_for

        if kwargs.get("annotations") is not None:
            return super().tool(name_or_fn, **kwargs)

        if callable(name_or_fn):  # bare @mcp.tool
            name = kwargs.get("name") or name_or_fn.__name__
            return super().tool(name_or_fn, annotations=annotations_for(name), **kwargs)

        explicit = name_or_fn if isinstance(name_or_fn, str) else kwargs.get("name")
        parent_tool = super().tool

        def decorator(fn):
            name = explicit or fn.__name__
            return parent_tool(name_or_fn, annotations=annotations_for(name), **kwargs)(fn)

        return decorator


# Create the FastMCP server instance
mcp = _AnnotatedFastMCP(
    name="py-tidymodels",
    instructions=SERVER_INSTRUCTIONS,
    lifespan=app_lifespan,
)
mcp.add_middleware(RateLimitMiddleware())

# Import tool modules to register them with the server.
# Each module is imported with per-module failure isolation: a single tool
# module that depends on an optional/uninstalled package (raising ImportError
# at import time) must not take down the entire server. Modules that import
# successfully still register all of their tools.
import importlib  # noqa: E402

_TOOL_MODULES = [
    "py_mcp.tools.metadata",
    "py_mcp.tools.data",
    "py_mcp.tools.modeling",
    "py_mcp.tools.recipes",
    "py_mcp.tools.tuning",
    "py_mcp.tools.evaluation",
    "py_mcp.tools.visualization",
    "py_mcp.tools.interpretation",
    "py_mcp.tools.advanced",
    "py_mcp.tools.governance",
    "py_mcp.tools.composition",
    "py_mcp.tools.workflowsets",
    "py_mcp.tools.sensitivity",
    "py_mcp.tools.search",
    "py_mcp.tools.optimize",
    "py_mcp.tools.planning",
    "py_mcp.tools.causal",
    "py_mcp.tools.lineage",
    "py_mcp.tools.signals",
    "py_mcp.tools.readers",
]

_FAILED_TOOL_MODULES = []
for _mod_name in _TOOL_MODULES:
    try:
        importlib.import_module(_mod_name)
    except ImportError as _exc:
        # Only a missing optional dependency is tolerated. Any other exception
        # (NameError, SyntaxError, ...) is a bug and must surface, not silently
        # drop tools.
        _FAILED_TOOL_MODULES.append(_mod_name)
        logger.warning(
            "Tool module %r failed to import and its tools will be unavailable: %s",
            _mod_name,
            _exc,
        )

if _FAILED_TOOL_MODULES:
    logger.warning(
        "%d of %d tool modules failed to load: %s",
        len(_FAILED_TOOL_MODULES),
        len(_TOOL_MODULES),
        ", ".join(_FAILED_TOOL_MODULES),
    )
    # Keep the advertised instructions consistent with the tools actually loaded.
    mcp.instructions = (mcp.instructions or "") + (
        "\n\nUnavailable (failed import): "
        + ", ".join(_FAILED_TOOL_MODULES)
        + ". See health://status."
    )


@mcp.resource(
    "health://status",
    name="server_health",
    description="Server health: fastmcp version, loaded and failed tool modules.",
    mime_type="application/json",
)
def server_health() -> str:
    """Report which tool modules loaded and which failed to import."""
    import json

    return json.dumps(
        {
            "status": "degraded" if _FAILED_TOOL_MODULES else "ok",
            "fastmcp_version": getattr(fastmcp, "__version__", "unknown"),
            "tool_modules_total": len(_TOOL_MODULES),
            "failed_tool_modules": list(_FAILED_TOOL_MODULES),
        },
        indent=2,
    )


# Import resource and prompt modules to register MCP Resources/Prompts at startup.
# Uses the same explicit import pattern as tool modules above to avoid fragile
# side-effect imports that lint/import-pruning tools could silently remove.
_SIDE_EFFECT_MODULES = [
    "py_mcp.resources.catalogs",
    "py_mcp.resources.guide",
    "py_mcp.resources.apps",
    "py_mcp.prompts.workflows",
]

for _mod_name in _SIDE_EFFECT_MODULES:
    try:
        importlib.import_module(_mod_name)
    except ImportError as _exc:
        _FAILED_TOOL_MODULES.append(_mod_name)
        logger.warning(
            "Module %r failed to import: %s",
            _mod_name,
            _exc,
        )
