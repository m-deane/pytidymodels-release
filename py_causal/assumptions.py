"""Deterministic pre-estimation checks for causal-effect estimation.

``check_causal_assumptions`` tests what the data *can* say about the setup of a
treatment-effect analysis (binary treatment, no outcome/treatment leakage into
the covariates, enough observations per arm, covariate balance, propensity
overlap). It cannot test unconfoundedness or whether a covariate is a collider
or mediator; that always appears as an ``untestable`` info finding so a report
never reads as a clean bill of health.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .diagnostics import balance_check, overlap_check

_MIN_ARM = 20


def _f(severity: str, code: str, message: str, **extra: Any) -> Dict[str, Any]:
    return {"severity": severity, "code": code, "message": message, **extra}


def check_causal_assumptions(
    data: pd.DataFrame,
    outcome: str,
    treatment: str,
    covariates: Sequence[str],
    smd_threshold: float = 0.1,
    overlap_bounds: tuple = (0.05, 0.95),
    max_outside_overlap: float = 0.05,
) -> Dict[str, Any]:
    """Check the testable assumptions behind a treatment-effect estimate.

    Args:
        data: DataFrame with outcome, treatment and covariate columns.
        outcome: Outcome column.
        treatment: Treatment column; must be binary 0/1.
        covariates: Candidate adjustment covariates (numeric).
        smd_threshold: Standardised mean difference above which a covariate is
            reported as imbalanced (0.1 is the usual rule of thumb).
        overlap_bounds: Propensity range regarded as adequate overlap.
        max_outside_overlap: Share of rows allowed outside ``overlap_bounds``
            before ``poor_overlap`` is reported.

    Returns:
        ``{"ok": bool, "n": int, "n_treated": int, "n_control": int,
        "findings": [...], "balance": [...]}``. ``ok`` is False when any finding
        has severity ``error``. Findings carry ``severity``/``code``/``message``.

    Raises:
        ValueError: if a named column is missing from ``data``.
    """
    covariates = list(covariates)
    missing = [c for c in [outcome, treatment, *covariates] if c not in data.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}. Available: {list(data.columns)}")

    findings: List[Dict[str, Any]] = []
    if outcome in covariates:
        findings.append(
            _f(
                "error",
                "outcome_in_covariates",
                f"Outcome '{outcome}' is listed as a covariate; this leaks the answer.",
            )
        )
    if treatment in covariates:
        findings.append(
            _f(
                "error",
                "treatment_in_covariates",
                f"Treatment '{treatment}' is listed as a covariate.",
            )
        )
    covariates = [c for c in covariates if c not in (outcome, treatment)]

    t = data[treatment]
    values = set(pd.unique(t.dropna()).tolist())
    binary = values <= {0, 1} and len(values) == 2
    if not binary:
        findings.append(
            _f(
                "error",
                "treatment_not_binary",
                f"Treatment '{treatment}' must contain exactly the values 0 and 1; "
                f"found {sorted(map(str, values))[:6]}.",
            )
        )

    non_numeric = [c for c in covariates if not pd.api.types.is_numeric_dtype(data[c])]
    if non_numeric:
        findings.append(
            _f(
                "error",
                "non_numeric_covariate",
                f"Covariates must be numeric; encode or drop: {non_numeric}.",
            )
        )
    covariates = [c for c in covariates if c not in non_numeric]

    for col in [outcome, treatment, *covariates]:
        n_na = int(data[col].isna().sum())
        if n_na:
            findings.append(
                _f(
                    "error",
                    "missing_values",
                    f"'{col}' has {n_na} missing value(s); impute or drop rows first.",
                    column=col,
                )
            )

    n_treated = int((t == 1).sum()) if binary else 0
    n_control = int((t == 0).sum()) if binary else 0
    if binary:
        for name, n in (("treated", n_treated), ("control", n_control)):
            if n < _MIN_ARM:
                findings.append(
                    _f(
                        "warning",
                        "small_arm",
                        f"Only {n} {name} observation(s); estimates will be unstable.",
                    )
                )

    balance_rows: List[Dict[str, Any]] = []
    blocking = any(f["severity"] == "error" for f in findings)
    if binary and covariates and not blocking and n_treated and n_control:
        bal = balance_check(data, treatment, covariates)
        balance_rows = bal.to_dict("records")
        for row in balance_rows:
            if row["smd"] > smd_threshold:
                findings.append(
                    _f(
                        "warning",
                        "imbalanced_covariate",
                        f"'{row['covariate']}' is imbalanced between arms "
                        f"(SMD {row['smd']:.2f} > {smd_threshold}).",
                        column=row["covariate"],
                        smd=float(row["smd"]),
                    )
                )
        ps = overlap_check(data, treatment, covariates)["propensity_score"].to_numpy()
        lo, hi = overlap_bounds
        outside = float(np.mean((ps < lo) | (ps > hi)))
        if outside > max_outside_overlap:
            findings.append(
                _f(
                    "warning",
                    "poor_overlap",
                    f"{outside:.0%} of rows have a propensity score outside "
                    f"[{lo}, {hi}]; treated and control are barely comparable there.",
                    share_outside=outside,
                )
            )

    findings.append(
        _f(
            "info",
            "untestable",
            "Unconfoundedness (no omitted confounders) and whether any covariate is a "
            "collider or a mediator cannot be tested from data; justify them with "
            "domain knowledge.",
        )
    )
    return {
        "ok": not any(f["severity"] == "error" for f in findings),
        "n": int(len(data)),
        "n_treated": n_treated,
        "n_control": n_control,
        "findings": findings,
        "balance": balance_rows,
    }
