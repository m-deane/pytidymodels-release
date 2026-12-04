"""MCP tool that scores a registered workflow as a point-in-time trading signal.

``py_signals.tidymodels.signals_from_workflow`` takes a ``frames_for`` callable.
An MCP client cannot send code, so this tool replaces the callable with a fixed,
declarative point-in-time rule applied to a registered dataset:

* fit frame:     rows with ``pub_col <= vintage`` whose ``date_col`` month is
  strictly before the vintage's month
* predict frame: rows with ``pub_col <= vintage`` whose ``date_col`` month is the
  vintage's month or later, the first ``n_ahead + 1`` of them (M+0 through
  M+``n_ahead``)

The rule compares calendar months. On daily data, rows from early in the vintage
month therefore sit in the predict frame rather than the fit frame, so the model
is fitted on slightly less history; that is the cost of forecasting M+0.

Nothing a client sends is evaluated as code. The workflow is taken from a
registered ``WorkflowFit`` (its unfitted ``workflow`` spec) and refit at every
vintage; the stored fit itself is never modified.
"""

import json
import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.signals")

_MAX_VINTAGES = 120
_MAX_AHEAD = 24


def _metric_line(row: Dict[str, Any]) -> str:
    """One bullet for a metric row. An undefined value (NaN or null) reads ``undefined``.

    ``n`` is the number of cohorts scored, so ``undefined over n=14`` means the 14
    cohorts were scored but the statistic cannot be computed (for example a constant
    divergence), not that there was no data.
    """
    value = row["value"]
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        shown = "undefined"
    else:
        shown = str(value)
    return f"- {row['metric']} (M+{row['horizon']}): {shown} over n={row['n']}"


def _dataset(ctx: Context, dataset_id: str, label: str) -> pd.DataFrame:
    try:
        return ctx.lifespan_context.datasets.get(dataset_id)
    except KeyError as exc:
        raise MCPToolError(
            f"{label} dataset '{dataset_id}' not found in the registry",
            str(exc),
            "Register it with load_dataset first, then pass the returned dataset_id.",
        ) from exc


def _json_list(raw: str, name: str) -> List[Any]:
    try:
        parsed = json.loads(raw) if raw and str(raw).strip() else None
    except json.JSONDecodeError as exc:
        raise MCPToolError(
            f"{name} is not valid JSON", str(exc), f"Pass {name} as a JSON list."
        ) from exc
    if not isinstance(parsed, list) or not parsed:
        raise MCPToolError(
            f"{name} must be a non-empty JSON list",
            f"Got {type(parsed).__name__ if parsed is not None else 'nothing'}",
            f'Example: {name}=\'["a", "b"]\'.',
        )
    return parsed


def _require_columns(frame: pd.DataFrame, columns: List[str], label: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise MCPToolError(
            f"{label} is missing columns {missing}",
            f"Available: {list(frame.columns)}",
            "Check the column-name arguments.",
        )


def _clean(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


@mcp.tool()
@handle_tool_error
def run_signal_workflow(
    ctx: Context,
    model_id: str,
    data_dataset_id: str,
    forwards_dataset_id: str,
    settlements_dataset_id: str,
    vintages: str,
    predictors: str,
    outcome: str,
    date_col: str = "date",
    pub_col: str = "publication_date",
    n_ahead: int = 3,
    target_period: str = "",
    product_type: str = "spread",
) -> str:
    """Score a workflow's fair values against a forward curve, point in time.

    The workflow behind ``model_id`` is refit at every vintage on rows that
    were published by that vintage and dated in a month before the vintage's
    month. It then predicts the vintage month (M+0) and the ``n_ahead`` months
    after it, and the result is aligned with the forward curve and settlements.
    The stored fit is not changed. No code is accepted: the point-in-time
    window is a fixed rule. On daily data, rows dated early in the vintage month
    go to the predict frame, so the fit sees slightly less history.

    Parameters
    ----------
    model_id : str
        Registered WorkflowFit. Its workflow spec is refit per vintage.
    data_dataset_id : str
        Dataset with ``date_col`` (target month), ``pub_col`` (when the row
        became known), the outcome, and the predictors.
    forwards_dataset_id : str
        Columns observation_date, target_period, forward_value.
    settlements_dataset_id : str
        Columns settlement_period, settlement_value.
    vintages : str
        JSON list of forecast dates, for example ["2024-03-01", "2024-04-01"].
    predictors : str
        JSON list of predictor column names.
    outcome : str
        Outcome column.
    date_col, pub_col : str
        Target-date and publication-date columns in the data dataset.
    n_ahead : int
        Horizons predicted beyond M+0 at each vintage (1 to 24); the predict
        frame holds the rows of months M+0 through M+``n_ahead`` (one row per
        month for monthly data). Scoring needs one row per target month, so
        daily data is refused before alignment with a ValueError that names
        target_period_format (two predictions of one vintage land on one period).
    target_period : str, optional
        Period to assess, such as "2024-06". Empty uses the latest M+1 period.
    product_type : str
        Product label passed to py_signals, for example "spread".
    """
    from py_signals.exceptions import TidySignalsError, VintageIntegrityError
    from py_signals.tidymodels import signals_from_workflow

    if not isinstance(n_ahead, int) or isinstance(n_ahead, bool) or not 1 <= n_ahead <= _MAX_AHEAD:
        raise MCPToolError(
            f"n_ahead must be an integer between 1 and {_MAX_AHEAD}",
            f"Got {n_ahead!r}",
            f"Use a value from 1 to {_MAX_AHEAD}.",
        )
    vintage_list = _json_list(vintages, "vintages")
    if len(vintage_list) > _MAX_VINTAGES:
        raise MCPToolError(
            f"Too many vintages ({len(vintage_list)})",
            f"Each vintage refits the workflow; the limit is {_MAX_VINTAGES}",
            "Pass fewer forecast dates.",
        )
    try:
        vintage_ts = [pd.Timestamp(v) for v in vintage_list]
    except (ValueError, TypeError) as exc:
        raise MCPToolError(
            "vintages contains a value that is not a date", str(exc), "Use ISO dates."
        ) from exc
    predictor_list = [str(p) for p in _json_list(predictors, "predictors")]

    try:
        fitted = ctx.lifespan_context.models.get(model_id)
    except KeyError as exc:
        raise MCPToolError(
            f"Model '{model_id}' not found in the registry",
            str(exc),
            "Use build_and_fit_workflow first, then pass the returned model_id.",
        ) from exc
    wf = getattr(fitted, "workflow", None)
    if wf is None or not hasattr(fitted, "predict") or not hasattr(wf, "fit"):
        raise MCPToolError(
            f"Model '{model_id}' is not a fitted workflow",
            f"Got {type(fitted).__name__}",
            "Register a WorkflowFit via build_and_fit_workflow.",
        )

    data = _dataset(ctx, data_dataset_id, "Data").copy()
    forwards = _dataset(ctx, forwards_dataset_id, "Forwards")
    settlements = _dataset(ctx, settlements_dataset_id, "Settlements")
    _require_columns(data, [date_col, pub_col, outcome] + predictor_list, "Data dataset")
    _require_columns(forwards, ["observation_date", "target_period", "forward_value"], "Forwards")
    _require_columns(settlements, ["settlement_period", "settlement_value"], "Settlements")
    data[date_col] = pd.to_datetime(data[date_col])
    data[pub_col] = pd.to_datetime(data[pub_col])
    data = data.sort_values(date_col).reset_index(drop=True)

    def frames_for(vintage: pd.Timestamp):
        known = data[data[pub_col] <= vintage]
        vintage_month = vintage.to_period("M")
        row_month = known[date_col].dt.to_period("M")
        fit_frame = known[row_month < vintage_month]
        # Months M+0 .. M+n_ahead, whatever the row frequency (daily data has
        # many rows per month, so a row count would stay inside M+0).
        pred_frame = known[(row_month >= vintage_month) & (row_month <= vintage_month + n_ahead)]
        if fit_frame.empty or pred_frame.empty:
            raise MCPToolError(
                f"No usable rows at vintage {vintage:%Y-%m-%d}",
                f"fit rows={len(fit_frame)}, predict rows={len(pred_frame)}",
                "Choose vintages with published history and published future predictors.",
            )
        return fit_frame, pred_frame

    try:
        result = signals_from_workflow(
            wf,
            vintage_ts,
            frames_for,
            forwards,
            settlements,
            predictors=predictor_list,
            outcome=outcome,
            date_col=date_col,
            pub_col=pub_col,
            target_period=target_period or None,
            product_type=product_type,
        )
    except VintageIntegrityError as exc:
        raise MCPToolError(
            "Look-ahead detected", str(exc), "Check pub_col; a row was published after its vintage."
        ) from exc
    except (TidySignalsError, ValueError, KeyError, IndexError) as exc:
        raise MCPToolError(
            "Signal scoring rejected the request",
            f"{type(exc).__name__}: {exc}",
            "Check that forwards and settlements cover the vintages and target periods.",
        ) from exc

    assessment = result.assessment
    assessment_dict: Dict[str, Any] = (
        assessment.to_dict() if hasattr(assessment, "to_dict") else {"repr": str(assessment)}
    )
    metrics = result.metrics.to_dict(orient="records")
    payload = {
        "n_vintages": len(vintage_ts),
        "n_panel_rows": int(len(result.panel.to_dataframe())),
        "assessment": _clean(assessment_dict),
        "metrics": _clean(metrics),
    }
    logger.info("run_signal_workflow model=%s vintages=%d", model_id, len(vintage_ts))

    lines = ["## Signal workflow", ""]
    lines.append(
        f"Refit {payload['n_vintages']} vintages, {payload['n_panel_rows']} panel rows. "
        f"Assessed {assessment_dict.get('target_period')} at "
        f"M+{assessment_dict.get('horizon')}: {assessment_dict.get('recommendation')} "
        f"({assessment_dict.get('confidence')} confidence)."
    )
    for row in payload["metrics"]:
        lines.append(_metric_line(row))
    lines += ["", "```json", json.dumps(payload, default=str), "```"]
    return "\n".join(lines)
