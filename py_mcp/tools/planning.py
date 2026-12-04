"""MCP tool for planning resampling schemes with a built-in leakage audit."""

import json
import logging
from typing import Optional

from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.planning")

SCHEMES = (
    "time_series_cv",
    "time_series_nested_cv",
    "time_series_global_cv",
    "purged_cv",
    "vfold_cv",
    "group_vfold_cv",
)
_MAX_FOLDS_LISTED = 50


def _period(value: str):
    """'60' -> 60 rows; '3 months' stays a period string; '' -> None."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def _fold_rows(cv) -> list:
    rows = []
    for rs in list(cv)[:_MAX_FOLDS_LISTED]:
        row = {
            "id": str(rs.split.id),
            "n_train": int(len(rs.split.in_id)),
            "n_test": int(len(rs.split.out_id)),
        }
        date_col = getattr(cv, "date_column", None)
        if date_col and date_col in rs.split.data.columns:
            tr, te = rs.training()[date_col], rs.testing()[date_col]
            row.update(
                train_start=str(tr.min()),
                train_end=str(tr.max()),
                test_start=str(te.min()),
                test_end=str(te.max()),
            )
        rows.append(row)
    return rows


@mcp.tool(output_schema=None)
@handle_tool_error
def plan_resamples(
    ctx: Context,
    dataset_id: str,
    scheme: str = "time_series_cv",
    date_column: str = "",
    group_column: str = "",
    initial: str = "",
    assess: str = "",
    skip: str = "0",
    lag: str = "0",
    cumulative: bool = True,
    slice_limit: Optional[int] = None,
    v: int = 5,
    purge: str = "0",
    embargo: str = "0",
    target_horizon: int = 0,
) -> str:
    """Build a resampling scheme and audit it for leakage before any model is fit.

    Use before ``fit_workflowset`` / ``tune_hyperparameters`` for time-series or
    panel data, or to check a scheme proposed by someone else. Nothing is stored.

    Schemes: ``time_series_cv`` (rolling/expanding origin; needs ``date_column``,
    ``initial``, ``assess``), ``time_series_nested_cv`` (per-group CV; needs
    ``group_column`` too), ``time_series_global_cv`` (same folds for all groups),
    ``purged_cv`` (blocked K-fold with ``purge``/``embargo``), ``vfold_cv``
    (random; NOT safe for time series) and ``group_vfold_cv`` (needs ``group_column``).
    Periods accept a row count ("60") or a period ("3 months").

    ``target_horizon`` is the number of rows the label spans (forecast horizon);
    the audit warns when training ends closer than that to the assessment window.

    Returns JSON: ``audit`` (``ok`` and ``findings`` with severity/code/fold/message),
    ``folds`` (sizes and date ranges, first 50) and the arguments used. Fix every
    ``error`` finding before fitting; ``warning`` findings are likely mistakes.
    """
    from py_rsample import (
        audit_resamples,
        group_vfold_cv,
        purged_cv,
        time_series_cv,
        time_series_global_cv,
        time_series_nested_cv,
        vfold_cv,
    )

    if scheme not in SCHEMES:
        raise MCPToolError(
            f"Unknown scheme '{scheme}'",
            f"Valid schemes: {', '.join(SCHEMES)}",
            "Pick one of the listed schemes",
        )
    data = ctx.lifespan_context.datasets.get(dataset_id)

    def need(col, label):
        if not col:
            raise MCPToolError(
                f"'{label}' is required for scheme '{scheme}'",
                f"Available columns: {list(data.columns)}",
                f"Pass {label}=<column name>",
            )
        if col not in data.columns:
            raise MCPToolError(
                f"Column '{col}' not found",
                f"Available columns: {list(data.columns)}",
                "Check the spelling",
            )

    ts_schemes = ("time_series_cv", "time_series_nested_cv", "time_series_global_cv")
    if scheme in ts_schemes:
        need(date_column, "date_column")
        if _period(initial) is None or _period(assess) is None:
            raise MCPToolError(
                f"'initial' and 'assess' are required for scheme '{scheme}'",
                "They set the first training window and the test window",
                "e.g. initial='365 days', assess='30 days' (or row counts such as '100')",
            )
    if scheme in ("time_series_nested_cv", "time_series_global_cv", "group_vfold_cv"):
        need(group_column, "group_column")
    if scheme == "purged_cv" and date_column:
        need(date_column, "date_column")

    common = dict(
        initial=_period(initial),
        assess=_period(assess),
        skip=_period(skip) or 0,
        lag=_period(lag) or 0,
        cumulative=cumulative,
        slice_limit=slice_limit,
    )
    try:
        if scheme == "time_series_cv":
            cv = time_series_cv(data, date_column, **common)
            audits = {"all": audit_resamples(cv, date_column, target_horizon, scheme="forward")}
            folds = _fold_rows(cv)
        elif scheme in ("time_series_nested_cv", "time_series_global_cv"):
            fn = (
                time_series_nested_cv
                if scheme == "time_series_nested_cv"
                else time_series_global_cv
            )
            per_group = fn(data, group_column, date_column, **common)
            if scheme == "time_series_global_cv":
                first = next(iter(per_group))
                audits = {
                    "all": audit_resamples(
                        per_group[first], date_column, target_horizon, scheme="forward"
                    )
                }
                folds = _fold_rows(per_group[first])
            else:
                audits = {
                    g: audit_resamples(c, date_column, target_horizon, scheme="forward")
                    for g, c in per_group.items()
                }
                first = next(iter(per_group))
                folds = _fold_rows(per_group[first])
        elif scheme == "purged_cv":
            cv = purged_cv(
                data,
                date_column or None,
                v=v,
                purge=_period(purge) or 0,
                embargo=_period(embargo) or 0,
            )
            audits = {
                "all": audit_resamples(cv, date_column or None, target_horizon, scheme="blocked")
            }
            folds = _fold_rows(cv)
        elif scheme == "vfold_cv":
            cv = vfold_cv(data, v=v)
            audits = {"all": audit_resamples(cv, None, target_horizon, scheme="random")}
            folds = _fold_rows(cv)
        else:  # group_vfold_cv
            cv = group_vfold_cv(data, group_col=group_column, v=v)
            audits = {
                "all": audit_resamples(
                    cv, None, target_horizon, scheme="grouped", group_column=group_column
                )
            }
            folds = _fold_rows(cv)
    except ValueError as exc:
        raise MCPToolError(
            "Could not build the resampling scheme",
            str(exc),
            "Adjust initial/assess/v so folds fit the data; sort by date first",
        ) from exc

    findings = []
    for key, audit in audits.items():
        for f in audit.to_dict()["findings"]:
            findings.append({**f, **({"group": key} if key != "all" else {})})
    if scheme == "vfold_cv" and date_column:
        findings.append(
            {
                "severity": "warning",
                "code": "random_folds_on_time_series",
                "fold": None,
                "message": "vfold_cv shuffles rows, so training data can come after the test "
                "rows. Use time_series_cv or purged_cv for time series.",
            }
        )
    report = {
        "scheme": scheme,
        "n_folds": (
            sum(a.n_folds for a in audits.values())
            if scheme == "time_series_nested_cv"
            else next(iter(audits.values())).n_folds
        ),
        "audit": {
            "ok": not any(f["severity"] == "error" for f in findings),
            "counts": {
                s: sum(f["severity"] == s for f in findings) for s in ("error", "warning", "info")
            },
            "findings": findings,
        },
        "folds": folds,
        "arguments": {
            "date_column": date_column,
            "group_column": group_column,
            "initial": initial,
            "assess": assess,
            "skip": skip,
            "lag": lag,
            "cumulative": cumulative,
            "v": v,
            "purge": purge,
            "embargo": embargo,
            "target_horizon": target_horizon,
        },
    }
    return json.dumps(report, indent=2, default=str)
