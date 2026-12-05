"""MCP tools for causal effect estimation, always paired with assumption checks."""

import json
import logging

from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.causal")

METHODS = ("aipw", "t-learner", "s-learner", "x-learner")


def _dataset(ctx, dataset_id, outcome, treatment, covariates):
    data = ctx.lifespan_context.datasets.get(dataset_id)
    missing = [c for c in [outcome, treatment, *covariates] if c not in data.columns]
    if missing:
        raise MCPToolError(
            f"Columns not found: {missing}",
            f"Available columns: {list(data.columns)}",
            "Check the spelling; use explore_dataset to see columns",
        )
    if not covariates:
        raise MCPToolError(
            "At least one covariate is required",
            "Covariates are the variables adjusted for when comparing treated and control",
            "Pass covariates=['col1', 'col2']",
        )
    return data


@mcp.tool(output_schema=None)
@handle_tool_error
def check_causal_assumptions(
    ctx: Context,
    dataset_id: str,
    outcome: str,
    treatment: str,
    covariates: list[str],
    smd_threshold: float = 0.1,
) -> str:
    """Check the testable assumptions before estimating a treatment effect.

    Reports (JSON): binary 0/1 treatment, outcome/treatment leaking into the
    covariates, missing or non-numeric covariates, arm sizes, covariate balance
    (standardised mean difference above ``smd_threshold``) and propensity overlap.
    Unconfoundedness and collider/mediator status cannot be tested from data and
    always appear as an ``untestable`` info finding: justify them yourself.
    Fix every ``error`` finding before calling ``estimate_treatment_effect``.
    """
    from py_causal import check_causal_assumptions as _check

    data = _dataset(ctx, dataset_id, outcome, treatment, covariates)
    return json.dumps(
        _check(data, outcome, treatment, covariates, smd_threshold=smd_threshold),
        indent=2,
        default=float,
    )


def _run_meta_learner_ate(data, outcome, treatment, covariates, method):
    """Meta-learner ATE with its bootstrap CI.

    Module-level (picklable) so ``run_with_timeout`` can execute it in a
    worker process.
    """
    from py_causal import estimate_ate

    est = estimate_ate(data, outcome, treatment, covariates, method=method)
    return {
        "method": method,
        "ate": float(est.ate),
        "ci_95": [float(est.ate_ci[0]), float(est.ate_ci[1])],
        "n_used": int(len(data)),
    }


@mcp.tool(output_schema=None)
@handle_tool_error
def estimate_treatment_effect(
    ctx: Context,
    dataset_id: str,
    outcome: str,
    treatment: str,
    covariates: list[str],
    method: str = "aipw",
) -> str:
    """Estimate the average treatment effect (ATE) and return it with the assumption checks.

    ``method``: ``aipw`` (doubly-robust, with standard error, CI and p-value; the
    default), or the meta-learners ``t-learner`` / ``s-learner`` / ``x-learner``
    (point estimate and 95% CI). The treatment must be binary 0/1 and covariates
    numeric. The result always includes the ``assumptions`` block from
    ``check_causal_assumptions``; an estimate with ``assumptions.ok == false`` is
    not trustworthy and is refused (fix the errors first).
    """
    from py_causal import aipw_ate, check_causal_assumptions as _check

    if method not in METHODS:
        raise MCPToolError(
            f"Unknown method '{method}'",
            f"Valid methods: {', '.join(METHODS)}",
            "Use 'aipw' unless you need a meta-learner",
        )
    data = _dataset(ctx, dataset_id, outcome, treatment, covariates)
    checks = _check(data, outcome, treatment, covariates)
    if not checks["ok"]:
        errors = [f["message"] for f in checks["findings"] if f["severity"] == "error"]
        raise MCPToolError(
            "Assumption checks failed; no estimate produced",
            " | ".join(errors),
            "Fix these with transform_dataset, then call again",
        )
    covs = [c for c in covariates if c not in (outcome, treatment)]
    if method == "aipw":
        est = aipw_ate(data, outcome, treatment, covs)
        result = {
            "method": "aipw",
            "ate": float(est.ate),
            "std_error": float(est.std_error),
            "ci_95": [float(est.ate_ci[0]), float(est.ate_ci[1])],
            "p_value": float(est.p_value),
            "n_used": int(est.n_used),
            "n_trimmed": int(est.n_trimmed),
        }
    else:
        # The meta-learner CI is a bootstrap that refits the learner on every
        # resample (hundreds of fits), so it runs in the killable worker bounded
        # by COMPUTATION_TIMEOUT_SECONDS, like the tuning tools.
        from py_mcp.progress import mcp_progress
        from py_mcp.timeouts import current_timeout_seconds, run_with_timeout

        on_progress, heartbeat = mcp_progress(ctx, "estimate_treatment_effect")
        on_progress(
            0.0,
            current_timeout_seconds() or None,
            f"estimate_treatment_effect: fitting {method} with bootstrap CI",
        )
        result = run_with_timeout(
            _run_meta_learner_ate,
            dict(
                data=data,
                outcome=outcome,
                treatment=treatment,
                covariates=covs,
                method=method,
            ),
            tool_name="estimate_treatment_effect",
            on_progress=on_progress,
            heartbeat=heartbeat,
        )
    result["assumptions"] = checks
    return json.dumps(result, indent=2, default=float)
