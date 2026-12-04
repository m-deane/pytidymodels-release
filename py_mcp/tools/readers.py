"""Read-only broom and forecast-table tools.

Each tool checks bounds before it calls the library. None of them replace the
object stored in the model registry.
"""

import json
import math
from typing import Any, Optional

import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.resources.apps import TIDY_MODEL_APP
from py_mcp.serialization import dataframe_to_markdown
from py_mcp.server import mcp
from py_parsnip import augment, glance, multi_predict, tidy
from py_workflows import forecast_table

_SECRET_KEYS = frozenset({"api_key", "secret", "token", "authorization", "ask_omega"})
_CALLABLE_KEYS = frozenset({"callable", "function", "func", "fn", "code", "callback"})
_CALLABLE_TYPES = frozenset({"callable", "function", "code"})
ASK_OMEGA = ("ask_omega", "ask omega")
_MAX_ROWS = 500
_MAX_VALUES = 20
_MAX_MODELS = 20


def _loads(raw: str, name: str) -> Any:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise MCPToolError(
            f"{name} is not valid JSON",
            str(exc),
            f"Pass {name} as a JSON string.",
        ) from exc


def _reject_tree(node: Any) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            lowered = str(key).lower()
            if lowered in _SECRET_KEYS or lowered in _CALLABLE_KEYS:
                raise MCPToolError(
                    f"{key} is not accepted",
                    "Reader tools do not take secrets or callables.",
                    "Pass a registered model id and plain JSON values.",
                )
            if lowered in {"type", "kind"} and str(value).lower() in _CALLABLE_TYPES:
                raise MCPToolError(
                    "callable values are not accepted",
                    "Reader tools do not execute caller code.",
                    "Pass plain numbers and column values.",
                )
            _reject_tree(value)
    elif isinstance(node, list):
        for item in node:
            _reject_tree(item)


def validate_reader_bounds(
    payload: Any,
    *,
    model_id: Optional[str] = None,
    model_ids: Optional[list] = None,
) -> None:
    """Reject an empty id, a secret, a callable, or an Ask Omega token."""
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise MCPToolError(
            "model_id is required",
            "The argument was empty.",
            "Pass a model id from build_and_fit_workflow.",
        )
    if model_ids is not None:
        if not isinstance(model_ids, list) or not model_ids:
            raise MCPToolError(
                "model_ids must list at least one registered model",
                "The argument was empty or not a JSON list.",
                "Pass a JSON list of model ids.",
            )
        if len(model_ids) > _MAX_MODELS:
            raise MCPToolError(
                f"model_ids accepts at most {_MAX_MODELS} models",
                f"Received {len(model_ids)}.",
                f"Pass 1 to {_MAX_MODELS} model ids.",
            )
        if any(not isinstance(item, str) or not item.strip() for item in model_ids):
            raise MCPToolError(
                "each model id must be a non-empty string",
                "One entry was not a string.",
                "Pass the ids returned when the models were registered.",
            )
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    lowered = text.lower()
    for token in ASK_OMEGA:
        if token in lowered:
            raise MCPToolError(
                "Ask Omega is not available",
                "This server has no Ask Omega tool, resource, or prompt.",
                "Use the reader tools on a registered fit.",
            )
    _reject_tree(payload)


def _stored(ctx: Context, model_id: str) -> Any:
    try:
        return ctx.lifespan_context.models.get(model_id)
    except KeyError as exc:
        raise MCPToolError(
            str(exc),
            "The model id is not in the registry.",
            "Fit a model with build_and_fit_workflow first.",
        ) from exc


def _training_rows(fit: Any) -> Optional[int]:
    raw = getattr(fit, "_raw_training_data", None)
    if isinstance(raw, pd.DataFrame):
        return len(raw)
    inner = getattr(fit, "fit", None)
    model = inner if inner is not None and not isinstance(inner, type) else fit
    fit_data = getattr(model, "fit_data", None)
    if isinstance(fit_data, dict):
        for key in ("original_training_data", "_baked_training_data"):
            frame = fit_data.get(key)
            if isinstance(frame, pd.DataFrame):
                return len(frame)
    return None


def _records(parsed: Any, name: str, limit: int) -> pd.DataFrame:
    if not isinstance(parsed, list) or not parsed:
        raise MCPToolError(
            f"{name} must be a non-empty JSON list of rows",
            "The value was empty or not a list.",
            "Pass a JSON list of objects, one per row.",
        )
    if len(parsed) > limit:
        raise MCPToolError(
            f"{name} has {len(parsed)} rows, above the cap of {limit}",
            "The cap is checked before the library call.",
            f"Pass at most {limit} rows.",
        )
    return pd.DataFrame(parsed)


def _numbers(values: Any) -> list:
    if not isinstance(values, list) or not 1 <= len(values) <= _MAX_VALUES:
        raise MCPToolError(
            f"values must contain 1 to {_MAX_VALUES} numbers",
            f"Received {values!r}.",
            f"Pass a JSON list of at most {_MAX_VALUES} finite numbers.",
        )
    checked = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MCPToolError(
                "values must be numbers",
                f"Received {value!r}.",
                "Booleans and strings are rejected.",
            )
        if not math.isfinite(float(value)):
            raise MCPToolError(
                "values must be finite",
                f"Received {value!r}.",
                "Omit NaN and infinity.",
            )
        checked.append(value)
    return checked


@mcp.tool(app=TIDY_MODEL_APP, output_schema=None)
@handle_tool_error
def tidy_model(ctx: Context, model_id: str) -> str:
    """Tidy a registered fit. The stored object is not replaced."""
    validate_reader_bounds({}, model_id=model_id)
    fit = _stored(ctx, model_id)
    table = tidy(fit)
    return dataframe_to_markdown(table, title="Tidy")


@mcp.tool(output_schema=None)
@handle_tool_error
def glance_model(ctx: Context, model_id: str) -> str:
    """Glance a registered fit. The stored object is not replaced."""
    validate_reader_bounds({}, model_id=model_id)
    fit = _stored(ctx, model_id)
    table = glance(fit)
    return dataframe_to_markdown(table, title="Glance")


@mcp.tool(output_schema=None)
@handle_tool_error
def augment_model(ctx: Context, model_id: str, new_data: str = "", max_rows: int = 200) -> str:
    """Augment a registered fit. Row caps are checked before augment."""
    parsed = _loads(new_data, "new_data")
    validate_reader_bounds({"new_data": parsed, "max_rows": max_rows}, model_id=model_id)
    if (
        isinstance(max_rows, bool)
        or not isinstance(max_rows, int)
        or not 1 <= max_rows <= _MAX_ROWS
    ):
        raise MCPToolError(
            f"max_rows must be an integer from 1 to {_MAX_ROWS}",
            f"Received {max_rows!r}.",
            "The default is 200.",
        )
    fit = _stored(ctx, model_id)
    if parsed is None:
        rows = _training_rows(fit)
        if rows is None:
            raise MCPToolError(
                "this fit has no stored training frame",
                "augment needs rows to score.",
                "Pass new_data as a JSON list of rows.",
            )
        if rows > max_rows:
            raise MCPToolError(
                f"the training frame has {rows} rows, above max_rows {max_rows}",
                "The cap is checked before augment.",
                "Pass a smaller new_data list or raise max_rows up to 500.",
            )
        table = augment(fit)
    else:
        frame = _records(parsed, "new_data", max_rows)
        table = augment(fit, frame)
    return dataframe_to_markdown(table, max_rows=max_rows, title="Augmented rows")


@mcp.tool(output_schema=None)
@handle_tool_error
def multi_predict_model(
    ctx: Context, model_id: str, new_data: str, parameter: str, values: str
) -> str:
    """Predict several sub-models. The stored fit is not replaced."""
    parsed_rows = _loads(new_data, "new_data")
    parsed_values = _loads(values, "values")
    validate_reader_bounds(
        {"new_data": parsed_rows, "parameter": parameter, "values": parsed_values},
        model_id=model_id,
    )
    if not isinstance(parameter, str) or not parameter.strip():
        raise MCPToolError(
            "parameter is required",
            "Name the one sub-model parameter.",
            "Use penalty, trees, or neighbors.",
        )
    checked = _numbers(parsed_values)
    frame = _records(parsed_rows, "new_data", _MAX_ROWS)
    fit = _stored(ctx, model_id)
    table = multi_predict(fit, frame, **{parameter: checked})
    return dataframe_to_markdown(table, title="Multi predict")


@mcp.tool(output_schema=None)
@handle_tool_error
def forecast_table_model(ctx: Context, model_ids: str, descriptions: str = "") -> str:
    """List registered fits in a forecast table. This does not predict."""
    parsed_ids = _loads(model_ids, "model_ids")
    parsed_labels = _loads(descriptions, "descriptions")
    validate_reader_bounds(
        {"model_ids": parsed_ids, "descriptions": parsed_labels},
        model_ids=parsed_ids if isinstance(parsed_ids, list) else [],
    )
    if parsed_labels is not None:
        if not isinstance(parsed_labels, list) or len(parsed_labels) != len(parsed_ids):
            raise MCPToolError(
                "descriptions must have one string per model id",
                f"Received {parsed_labels!r}.",
                "Omit descriptions or pass a JSON list of the same length.",
            )
    fits = [_stored(ctx, model_id) for model_id in parsed_ids]
    table = forecast_table(*fits, descriptions=parsed_labels)
    frame = pd.DataFrame(
        {
            "model_id": [entry.model_id for entry in table.entries],
            "model_desc": [entry.model_desc for entry in table.entries],
        }
    )
    return dataframe_to_markdown(frame, title="Forecast table")
