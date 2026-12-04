"""MCP tools that search decision inputs on a registered fitted model.

The tools never refit. Predictions go through the stored fit. ``constraints``
is a JSON list of linear, ramp, or cumulative objects. Callables are rejected.
A JSON ``new_data`` list, or ``horizon`` greater than 1, searches a path with
``optimize_path``. One baseline object keeps today's ``optimize_inputs`` call.
``list_optimize_engines`` returns the solver registry and does not search.
"""

import json
import logging
from typing import Any, Dict, List, Optional

import pandas as pd

from py_mcp.errors import MCPToolError, handle_tool_error
from py_optimize.engines import list_engines
from py_optimize.optimize import optimize_inputs as run_optimize_inputs
from py_optimize.optimize import optimize_path as run_optimize_path
from py_optimize.result_access import result_summary

logger = logging.getLogger("py_mcp.tools.optimize")

_MAX_EVALS = 400
_MAX_STARTS = 32
# Same ceiling as generate_forecast. Uncapped horizon would copy the baseline
# row once per step before max_evals can bound the search.
_MAX_HORIZON = 10000
# Union of keys across rows, checked before DataFrame. Sparse rows would
# otherwise become a dense block of missing cells.
_MAX_ROW_COLUMNS = 400
_MAX_ROW_CELLS = 200_000
_REDUCERS = ("sum", "mean", "last")
_SCORERS = ("predict", "forecast")
_OBJECTIVES = ("maximize", "minimize", "target", "quantile", "cvar")
_METHODS = (
    "auto",
    "differential_evolution",
    "linprog",
    "milp",
    "slsqp",
    "trust_constr",
    "optuna",
    "cma",
    "tree_milp",
)
_CALLABLE_TYPES = frozenset({"callable", "function", "lambda", "code"})
_CALLABLE_KEYS = frozenset({"callable", "function", "func", "fn", "code", "lambda", "callback"})

# FastMCP is optional. Importing this module must still expose the parsers when
# it is missing (tests/test_mcp is the known baseline). The server imports this
# module after creating ``mcp``, so the success path still registers the tool.
try:
    from fastmcp import Context
    from py_mcp.server import mcp
except ImportError:
    Context = None  # type: ignore[assignment,misc]
    mcp = None  # type: ignore[assignment]


def _loads(raw: str, name: str) -> Any:
    """Parse a JSON argument, or None when the caller left it blank."""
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


def _object(raw: str, name: str, required: bool) -> Optional[Dict[str, Any]]:
    parsed = _loads(raw, name)
    if parsed is None:
        if required:
            raise MCPToolError(
                f"{name} is required",
                "The argument was empty",
                "Pass a JSON object. Example for decision_vars: "
                '{"price": {"low": 5, "high": 15}}.',
            )
        return None
    if not isinstance(parsed, dict):
        raise MCPToolError(
            f"{name} must be a JSON object",
            f"Got {type(parsed).__name__}",
            f"Pass {name} as a JSON object.",
        )
    return parsed


def _marks_callable(item: Dict[str, Any]) -> bool:
    """True when a JSON object is standing in for a constraint function."""
    kind = item.get("type")
    if isinstance(kind, str) and kind.strip().lower() in _CALLABLE_TYPES:
        return True
    return any(key in item for key in _CALLABLE_KEYS)


def _constraint_list(raw: str) -> Optional[List[Dict[str, Any]]]:
    parsed = _loads(raw, "constraints")
    if parsed is None:
        return None
    if not isinstance(parsed, list) or any(not isinstance(item, dict) for item in parsed):
        raise MCPToolError(
            "constraints must be a JSON list of linear constraint objects",
            "Each item needs coef, and lb and/or ub. Callables are not accepted.",
            'Example: [{"coef": {"price": 1, "promo": 2}, "ub": 20}].',
        )
    if any(_marks_callable(item) for item in parsed):
        raise MCPToolError(
            "constraints cannot include callables",
            "A constraint object marked callable, function, or code is not allowed",
            "Pass linear dicts, or ramp and cumulative dicts such as "
            '{"type": "ramp", "column": "price", "max_delta": 1.0}.',
        )
    return parsed


def _new_data_rows(raw: str, name: str = "new_data") -> Optional[List[Dict[str, Any]]]:
    """Parse a JSON list of row objects, or None when blank."""
    parsed = _loads(raw, name)
    if parsed is None:
        return None
    if not isinstance(parsed, list) or any(not isinstance(row, dict) for row in parsed):
        raise MCPToolError(
            f"{name} must be a JSON list of row objects",
            f"Got {type(parsed).__name__}",
            'Example: [{"price": 5}, {"price": 6}].',
        )
    if len(parsed) < 1:
        raise MCPToolError(
            f"{name} must include at least one row",
            "The list was empty",
            "Pass one JSON object per row.",
        )
    if len(parsed) > _MAX_HORIZON:
        raise MCPToolError(
            f"{name} has {len(parsed)} rows, which is too large",
            f"Maximum supported horizon is {_MAX_HORIZON}",
            "Pass fewer steps, or split the path into batches.",
        )
    columns: set[str] = set()
    for row in parsed:
        columns.update(row)
        if len(columns) > _MAX_ROW_COLUMNS or len(parsed) * len(columns) > _MAX_ROW_CELLS:
            raise MCPToolError(
                f"{name} would expand to {len(parsed) * len(columns)} cells",
                f"The cap is {_MAX_ROW_COLUMNS} columns and {_MAX_ROW_CELLS} cells, "
                "checked before a frame is built",
                "Use the same columns on every row.",
            )
    return parsed


def _horizon_steps(horizon: Any) -> int:
    """Positive step count. A blank value is one baseline row."""
    if horizon is None or horizon == "":
        return 1
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise MCPToolError(
            "horizon must be a positive integer",
            f"Got {horizon!r}",
            "Omit horizon for one baseline row, or pass an integer greater than 1.",
        )
    if horizon < 1:
        raise MCPToolError(
            "horizon must be at least 1",
            f"Got {horizon}",
            "Pass new_data, or a horizon of at least 1.",
        )
    if horizon > _MAX_HORIZON:
        raise MCPToolError(
            f"horizon={horizon} is too large",
            f"Maximum supported horizon is {_MAX_HORIZON}",
            "Reduce horizon or pass new_data in smaller batches.",
        )
    return horizon


def _baseline_from_training(ctx: Any, model_id: str) -> Dict[str, Any]:
    metadata = ctx.lifespan_context.models.get_metadata(model_id)
    train_id = metadata.get("dataset_id") if metadata else None
    if not train_id:
        raise MCPToolError(
            "No baseline row was provided",
            "The model has no registered training dataset to copy a row from",
            "Pass baseline as a JSON object with one value per column.",
        )
    try:
        frame = ctx.lifespan_context.datasets.get(train_id)
    except KeyError as exc:
        raise MCPToolError(
            f"Training dataset '{train_id}' is no longer registered",
            str(exc),
            "Pass baseline explicitly.",
        ) from exc
    if frame is None or len(frame) == 0:
        raise MCPToolError(
            "Training dataset is empty",
            "Cannot copy a baseline row",
            "Pass baseline explicitly.",
        )
    row = frame.iloc[0]
    baseline: Dict[str, Any] = {}
    for column, value in row.items():
        if hasattr(value, "item"):
            try:
                baseline[str(column)] = value.item()
                continue
            except (ValueError, AttributeError):
                pass
        baseline[str(column)] = None if value is None else value
    return baseline


def _render(result_dict: Dict[str, Any]) -> str:
    lines = ["## Optimised inputs", ""]
    for name, value in result_dict["best_inputs"].items():
        lines.append(f"- **{name}**: {value}")
    best_path = result_dict.get("best_path")
    if best_path:
        lines.append("")
        lines.append("Best path:")
        for index, step in enumerate(best_path):
            rendered = ", ".join(f"{key}={value}" for key, value in step.items())
            lines.append(f"- step {index}: {rendered}")
    lines.append("")
    if result_dict["predicted"] is None:
        lines.append(
            "No single predicted value is reported for a stacked group result; "
            "read the per-group values in `by_group`."
        )
    else:
        lines.append(
            f"Predicted {result_dict['predicted']} "
            f"(baseline {result_dict['baseline_predicted']}, "
            f"improvement {result_dict['improvement']})."
        )
    lines.append(
        f"Converged {result_dict['converged']} (solver success {result_dict['solver_success']})."
    )
    lines.append(f"Method `{result_dict['method']}`, {result_dict['n_evals']} evaluations.")
    warnings = result_dict.get("warnings") or []
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(result_dict, default=str))
    lines.append("```")
    return "\n".join(lines)


def optimize_inputs(
    ctx: Context,
    model_id: str,
    decision_vars: str,
    baseline: str = "",
    objective: str = "maximize",
    target: float = 0.0,
    constraints: str = "",
    fixed: str = "",
    method: str = "auto",
    n_starts: int = 8,
    max_evals: int = 80,
    seed: int = 1,
    expected_signs: str = "",
    new_data: str = "",
    horizon: int = 1,
    reduce: str = "sum",
    scorer: str = "predict",
    quantile: Optional[float] = None,
    alpha: Optional[float] = None,
    conf_level: Optional[float] = None,
    roll_forward: bool = False,
    group: str = "",
    history: str = "",
) -> str:
    """Search decision-variable bounds on a registered fitted model.

    Use this after build_and_fit_workflow. The model is not refit. Each
    candidate row is scored with the fitted recipe still applied. Pass
    ``new_data`` or ``horizon`` greater than 1 to search a whole path.

    Parameters
    ----------
    model_id : str
        Registered fit id.
    decision_vars : str
        JSON object. Continuous bounds are {"low": 0, "high": 5}. Integer
        bounds add "type": "integer". Categorical levels are
        {"type": "categorical", "levels": ["a", "b"]}.
    baseline : str, optional
        JSON object for the starting row. When empty, the first training
        row of the model's dataset is used. Ignored when ``new_data`` is set.
    objective : str
        "maximize", "minimize", "target", "quantile", or "cvar".
        "quantile" and "cvar" need a path (``new_data`` or ``horizon`` > 1).
    target : float
        Desired prediction when objective is "target". Ignored otherwise.
    quantile : float, optional
        Quantile level in (0, 1) when objective is "quantile". Forwarded to
        ``optimize_path``. Needs a path.
    alpha : float, optional
        Tail level in (0, 1] when objective is "cvar". Forwarded unchanged.
        The CVaR rule itself is not modified. Needs a path.
    constraints : str, optional
        JSON list of linear constraints, each {"coef": {...}, "lb": ..., "ub": ...},
        or ramp / cumulative objects. Callables are not accepted.
    fixed : str, optional
        JSON object of columns held at a constant value.
    method : str
        "auto", "differential_evolution", "linprog", "milp", "slsqp",
        "trust_constr", "optuna", "cma", or "tree_milp". "slsqp",
        "trust_constr", "optuna", "cma", and "tree_milp" are scalar
        ``optimize_inputs`` engines. "optuna" and "cma" need the
        ``[optimize]`` extra. A path (``new_data``, or ``horizon`` greater
        than 1) rejects ``method="milp"``. Use ``linprog`` or ``auto`` there.
    n_starts : int
        Random restarts for the heuristic path (1 to 32).
    max_evals : int
        Evaluation budget (1 to 400).
    seed : int
        Seed for the heuristic path. The same seed returns the same inputs.
    expected_signs : str, optional
        JSON object of column to +1, -1, or 0. A recommended move that
        contradicts a sign is reported in sign_check.
    new_data : str, optional
        JSON list of row objects, one per horizon step. When set, the search
        calls optimize_path instead of the single-row optimiser.
    horizon : int
        Steps to tile from the baseline row when ``new_data`` is omitted.
        Values greater than 1 call optimize_path. The default, 1, keeps the
        single-row search. Capped at 10000 so a small request cannot
        allocate a path of copies before the evaluation budget applies.
    reduce : str
        "sum", "mean", or "last". Passed to optimize_path. Default "sum".
    scorer : str
        "predict" or "forecast". Passed to optimize_path. Default "predict".
    conf_level : float, optional
        Forwarded to the forecast scorer on a path. ``None`` leaves the point
        path. Needs ``new_data`` or ``horizon`` > 1.
    roll_forward : bool
        When true, the path is scored by rolling the stored ``predict`` one
        step at a time. Needs ``new_data`` or ``horizon`` > 1. The stored
        model is not refit.
    group : str, optional
        One group of a nested fit. Empty leaves the library default: stack
        every group on a single row, and refuse a path that does not name one.
    history : str, optional
        JSON list of trailing rows (outcome included) for ``roll_forward=True``.
        Needs a path. Omitted from the library call when empty.
    """
    if objective not in _OBJECTIVES:
        raise MCPToolError(
            f"objective {objective!r} is not supported",
            "Allowed values are maximize, minimize, target, quantile, and cvar",
            "Pass objective='maximize', 'minimize', 'target', 'quantile', or 'cvar'.",
        )
    if method not in _METHODS:
        raise MCPToolError(
            f"method {method!r} is not supported",
            "Allowed values are " + ", ".join(_METHODS),
            "Pass one of those method names, or call list_optimize_engines.",
        )
    if n_starts < 1 or n_starts > _MAX_STARTS:
        raise MCPToolError(
            f"n_starts must be between 1 and {_MAX_STARTS}",
            f"Got {n_starts}",
            f"Use a value from 1 to {_MAX_STARTS}.",
        )
    if max_evals < 1 or max_evals > _MAX_EVALS:
        raise MCPToolError(
            f"max_evals must be between 1 and {_MAX_EVALS}",
            f"Got {max_evals}",
            f"Use a value from 1 to {_MAX_EVALS}.",
        )
    if reduce not in _REDUCERS:
        raise MCPToolError(
            f"reduce {reduce!r} is not supported",
            "Allowed values are sum, mean, and last",
            "Pass reduce='sum', 'mean', or 'last'.",
        )
    if scorer not in _SCORERS:
        raise MCPToolError(
            f"scorer {scorer!r} is not supported",
            "Allowed values are predict and forecast",
            "Pass scorer='predict' or 'forecast'.",
        )

    variables = _object(decision_vars, "decision_vars", required=True)
    if not variables:
        raise MCPToolError(
            "decision_vars is empty",
            "At least one column must be free to change",
            'Example: {"x": {"low": 0, "high": 5}}.',
        )
    rows = _new_data_rows(new_data)
    history_rows = _new_data_rows(history, "history")
    steps = _horizon_steps(horizon)
    held = _object(fixed, "fixed", required=False)
    signs = _object(expected_signs, "expected_signs", required=False)
    parsed_constraints = _constraint_list(constraints)
    use_path = rows is not None or steps > 1
    if use_path and rows is not None and steps > 1 and steps != len(rows):
        raise MCPToolError(
            "horizon does not match new_data",
            f"horizon is {steps} but new_data has {len(rows)} rows",
            "Omit horizon, or set it to the number of new_data rows.",
        )
    if objective == "quantile" and quantile is None:
        raise MCPToolError(
            "objective='quantile' requires quantile=",
            "No quantile level was provided",
            "Pass quantile as a float in (0, 1), and a path via new_data or horizon > 1.",
        )
    if objective == "cvar" and alpha is None:
        raise MCPToolError(
            "objective='cvar' requires alpha=",
            "No tail level was provided",
            "Pass alpha as a float in (0, 1], and a path via new_data or horizon > 1.",
        )
    path_reasons = []
    if objective in ("quantile", "cvar"):
        path_reasons.append(f"objective={objective!r}")
    if roll_forward:
        path_reasons.append("roll_forward=True")
    if conf_level is not None:
        path_reasons.append("conf_level")
    if quantile is not None and objective != "quantile":
        path_reasons.append("quantile")
    if alpha is not None and objective != "cvar":
        path_reasons.append("alpha")
    if history_rows is not None:
        path_reasons.append("history")
    if not use_path and path_reasons:
        raise MCPToolError(
            f"{', '.join(path_reasons)} needs new_data or horizon > 1",
            "A single baseline row is scored with optimize_inputs",
            "Pass a JSON list of rows as new_data, or set horizon greater than 1.",
        )
    if not use_path and scorer != "predict":
        raise MCPToolError(
            "scorer='forecast' needs new_data or horizon > 1",
            "A single baseline row is scored with optimize_inputs",
            "Pass a JSON list of rows as new_data, or set horizon greater than 1.",
        )
    if not use_path and reduce != "sum":
        raise MCPToolError(
            "reduce needs new_data or horizon > 1",
            f"Got reduce={reduce!r} on a single baseline row",
            "Pass new_data or horizon > 1 to reduce a path.",
        )

    row = _object(baseline, "baseline", required=False)
    if rows is None and row is None:
        row = _baseline_from_training(ctx, model_id)

    try:
        fit = ctx.lifespan_context.models.get(model_id)
    except KeyError as exc:
        raise MCPToolError(
            f"Model '{model_id}' not found in the registry",
            str(exc),
            "Use build_and_fit_workflow first, then pass the returned model_id.",
        ) from exc

    try:
        if use_path:
            if rows is None:
                path_rows: List[Dict[str, Any]] = [dict(row) for _ in range(steps)]
            else:
                path_rows = rows
            path_kwargs: Dict[str, Any] = {
                "objective": objective,
                "reduce": reduce,
                "target": float(target) if objective == "target" else None,
                "constraints": parsed_constraints,
                "fixed": held,
                "method": method,
                "n_starts": int(n_starts),
                "max_evals": int(max_evals),
                "seed": int(seed),
                "expected_signs": signs,
                "scorer": scorer,
                "roll_forward": bool(roll_forward),
                "quantile": None if quantile is None else float(quantile),
                "alpha": None if alpha is None else float(alpha),
                "conf_level": None if conf_level is None else float(conf_level),
            }
            if group:
                path_kwargs["group"] = group
            if history_rows is not None:
                path_kwargs["history"] = pd.DataFrame(history_rows)
            result = run_optimize_path(fit, path_rows, variables, **path_kwargs)
        else:
            scalar_kwargs: Dict[str, Any] = {
                "baseline": row,
                "decision_vars": variables,
                "objective": objective,
                "target": float(target) if objective == "target" else None,
                "constraints": parsed_constraints,
                "fixed": held,
                "method": method,
                "n_starts": int(n_starts),
                "max_evals": int(max_evals),
                "seed": int(seed),
                "expected_signs": signs,
            }
            if group:
                scalar_kwargs["group"] = group
            result = run_optimize_inputs(fit, **scalar_kwargs)
    except ValueError as exc:
        raise MCPToolError(
            "Optimisation rejected the request",
            str(exc),
            "Check that decision variables are raw predictors inside their bounds, "
            "and that the outcome or an outcome lag is not a decision variable.",
        ) from exc

    logger.info(
        "optimize_inputs model=%s method=%s evals=%s", model_id, result.method, result.n_evals
    )
    return _render(result_summary(result))


def list_optimize_engines() -> str:
    """List the py_optimize solver registry.

    One row per engine from ``list_engines()``: engine, kind, applies_to,
    extra, and available. SciPy is the core solver. ``slsqp``,
    ``trust_constr``, and ``tree_milp`` ship with it. The only optional
    solvers are cma and optuna, from the ``[optimize]`` extra. ``auto``,
    ``differential_evolution``, ``linprog``, and ``milp`` stay available
    without that extra. This tool does not fit or search.
    """
    frame = list_engines()
    lines = [
        "## Optimize engines",
        "",
        "| engine | kind | applies_to | extra | available |",
        "| --- | --- | --- | --- | --- |",
    ]
    records = []
    for row in frame.to_dict(orient="records"):
        extra = "" if row["extra"] is None else str(row["extra"])
        available = bool(row["available"])
        lines.append(
            f"| {row['engine']} | {row['kind']} | {row['applies_to']} | {extra} | {available} |"
        )
        records.append(
            {
                "engine": str(row["engine"]),
                "kind": str(row["kind"]),
                "applies_to": str(row["applies_to"]),
                "extra": extra,
                "available": available,
            }
        )
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(records))
    lines.append("```")
    return "\n".join(lines)


if mcp is not None:
    optimize_inputs = mcp.tool()(handle_tool_error(optimize_inputs))
    list_optimize_engines = mcp.tool()(handle_tool_error(list_optimize_engines))
else:
    optimize_inputs = handle_tool_error(optimize_inputs)
    list_optimize_engines = handle_tool_error(list_optimize_engines)
