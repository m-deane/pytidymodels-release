"""
Error handling for MCP tools.

All tools use the @handle_tool_error decorator that maps py-tidymodels exceptions
to actionable MCP error messages.
"""

import functools
import logging
import traceback

logger = logging.getLogger("py_mcp")


class MCPToolError(Exception):
    """Structured MCP tool error with actionable suggestion.

    ``code`` is an optional machine-readable tag (e.g. ``"TIMEOUT"``,
    ``"RATE_LIMITED"``); when given it prefixes the message as ``"CODE: ..."``
    so agents can branch on it without parsing prose.
    """

    def __init__(
        self,
        what_went_wrong: str,
        explanation: str = "",
        suggestion: str = "",
        code: str = "",
    ):
        parts = [what_went_wrong]
        if explanation:
            parts.append(explanation)
        if suggestion:
            parts.append(suggestion)
        self.code = code
        self.message = ". ".join(parts)
        if code:
            self.message = f"{code}: {self.message}"
        super().__init__(self.message)

    def __reduce__(self):
        # Rebuild from the already-formatted message so the error survives a
        # round trip through a worker process (see py_mcp.timeouts).
        return (_rebuild_mcp_tool_error, (self.message, self.code))


def _rebuild_mcp_tool_error(message: str, code: str) -> "MCPToolError":
    err = MCPToolError(message)
    err.code = code
    return err


# Maps exception types to (explanation_template, suggestion_template)
_ERROR_MAP = {
    ValueError: (
        "Invalid parameter value",
        "Check the parameter values against the tool's documented options",
    ),
    KeyError: (
        "Resource not found",
        "Check the ID is correct. Use load_dataset to register data, or build_and_fit_workflow to create a model",
    ),
    ImportError: (
        "Required package not installed",
        "Install it with: pip install {package}",
    ),
    RuntimeError: (
        "Engine execution failed",
        "Try a different engine or check your data/formula",
    ),
    MemoryError: (
        "Insufficient memory",
        "Reduce data size or use fewer models",
    ),
    FileNotFoundError: (
        "File not found",
        "Check the file path exists and is accessible",
    ),
    TypeError: (
        "Type error in input data or parameters",
        "Check that column dtypes and parameter types match expectations",
    ),
    AttributeError: (
        "Attribute not found on model or data object",
        "The model may not support this operation. Check model type and engine",
    ),
}

try:
    import pandas as pd

    _ERROR_MAP[pd.errors.ParserError] = (
        "CSV parsing failed",
        "Check that the file is valid CSV with consistent delimiters and quoting",
    )
except ImportError:
    pass


# Cause-specific hints keyed on the exception message (checked in order, case-
# insensitive). They replace the per-type suggestion above when the message
# identifies the cause, so e.g. a missing date column is not routed to
# list_models. Tools can also attach ``exc.mcp_suggestion`` to an exception to
# supply their own hint, which wins over everything here.
_MESSAGE_HINTS = [
    (
        r"parse_dates|missing column|column.*not found|not in index|no such column",
        "Check the column names with explore_dataset (or the CSV header) and retry",
    ),
    (
        r"unknown engine|engine .*not (registered|supported|available)|no engine",
        "Use list_engines(model_type) to see the engines available for this model",
    ),
    (
        r"unknown model",
        "Use list_models to see valid model types",
    ),
    (
        r"unknown metric|metric .*not (found|supported)",
        "Use list_metrics to see valid metric names",
    ),
    (
        r"formula|patsy|formulaic",
        "Check the formula syntax (e.g. 'y ~ x1 + x2' or 'y ~ .') and that every term is a column",
    ),
    (
        r"dataset.*not found|unknown dataset",
        "Use list_registered_datasets to see loaded dataset IDs, or load_dataset to add one",
    ),
    (
        r"model.*not found|unknown model_id",
        "Use list_registered_models to see fitted model IDs",
    ),
]


def _hint_for(exc: Exception):
    """Return a cause-specific suggestion for ``exc``, or None."""
    own = getattr(exc, "mcp_suggestion", None)
    if own:
        return str(own)
    import re

    text = str(exc)
    for pattern, hint in _MESSAGE_HINTS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return hint
    return None


def handle_tool_error(func):
    """Decorator that converts py-tidymodels exceptions into structured MCP errors.

    When the ``mask_error_details`` setting is enabled, detailed error
    information is replaced with a generic message to avoid leaking
    internals.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except MCPToolError:
            raise  # Already formatted
        except Exception as exc:
            # Check whether error details should be masked
            try:
                from py_mcp.config import settings

                mask = settings.mask_error_details
            except Exception:
                mask = False

            if mask:
                logger.error(f"Tool {func.__name__} failed: {exc}", exc_info=True)
                raise MCPToolError(
                    "An error occurred",
                    "Internal error",
                    "Please try again or contact support",
                ) from exc

            exc_type = type(exc)
            # L-10: walk the MRO so a subclass of a mapped exception (e.g.
            # ModuleNotFoundError < ImportError) gets its base's message instead
            # of the generic fallback.
            explanation, suggestion = next(
                (_ERROR_MAP[base] for base in exc_type.__mro__ if base in _ERROR_MAP),
                ("An unexpected error occurred", "Check the error details and try again"),
            )

            # For ImportError (incl. ModuleNotFoundError), try to extract package name
            if issubclass(exc_type, ImportError):
                pkg = str(exc).split("'")[1] if "'" in str(exc) else str(exc)
                suggestion = suggestion.format(package=pkg)
            else:
                suggestion = _hint_for(exc) or suggestion

            logger.error(f"Tool {func.__name__} failed: {exc}", exc_info=True)
            raise MCPToolError(str(exc), explanation, suggestion) from exc

    return wrapper
