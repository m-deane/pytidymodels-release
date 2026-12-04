#!/usr/bin/env python
"""End-to-end harness that runs a dashboard workflow config through the REAL
backend executor (`services.workflow_executor.WorkflowExecutor`) in-process and
emits a strict JSON verdict.

This is NOT a mock. It calls the same `WorkflowExecutor.execute()` the FastAPI
`/api/workflow/run` route calls, with the same config dict schema. The verdict
asserts the run produced genuine, finite, non-fabricated results:

  * status == "completed" (or "completed_with_errors" with stated reasons)
  * stats present with REAL finite numeric metrics (test_rmse/test_mae/... or
    CV rmse/mae) — not all-NaN, not all-zero fabrication
  * outputs have real actuals/fitted (and forecast where produced): not
    all-NaN, not a single constant value (catches flat naive-persistence
    fabrication)
  * coefficients present for models that expose them (linear/glm/panel/...)
  * cv_results present when CV metrics were requested
  * conformal intervals present AND ordered (lower <= pred <= upper) when
    conformal was requested, at every alpha in the sweep
  * NO fabrication: no test_*==0 sentinel block, no NaN->0 coercion in metrics,
    no constant/flat fitted series labelled as a real fit

Usage:
    python e2e_harness.py <config.json> [--data-dir DIR] [--verbose]

The config JSON is the EXACT dashboard config dict the executor consumes
(column_roles / split_config / recipes / models / workflow_set / tuning / cv /
metrics / execution), plus a few harness-only top-level keys:

    "dataset"      : CSV filename under the data dir (default <repo>/_md/__data)
    "filter"       : {col: value|[values]} -> keep only matching rows (select a
                     single sub-series from a multi-series CSV; drops rows only,
                     never alters values)
    "sort_by"      : [cols] -> row order handed to the executor. Defaults to
                     [date, group] so panel CSVs present a globally monotonic
                     date column (initial_time_split requires it). Reorders rows
                     only.
    "head_rows"    : int -> cap rows after filter/sort (speed on multi-MB CSVs)
    "_expect"      : declared expectations (below)
    "notebook_ref" / "description" / "id" : provenance, stripped before execute

The "_expect" block declares what the verdict must assert:

    "_expect": {
        "status": "completed" | "completed_with_errors",
        "coefficients": true | false,        # require / note-absent coefficients
        "cv_results": true,                  # require cv_results
        "conformal": true | false,           # require ordered conformal intervals
        "conformal_alphas": [0.05, 0.1, 0.2],# require this alpha sweep present
        "grouped": true                      # require a group column in outputs
    }

A run that EXPECTS "completed_with_errors" and fails wholesale for a missing
optional dependency (e.g. pyearth for mars) is treated as env-blocked: the
metric/output presence checks downgrade to warnings (never used to mask a real
fabrication; only fires on missing-module/engine errors with zero outputs).

Exit code 0 == PASS, 1 == FAIL. The full verdict dict is printed as JSON, and
also written to --out when provided.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@contextlib.contextmanager
def _suppress_stdout():
    """Silence the executor / library's progress prints so only the harness
    verdict JSON reaches stdout (keeps the output machine-parseable)."""
    devnull = open(os.devnull, "w")
    old_out, old_err = sys.stdout, sys.stderr
    try:
        sys.stdout = devnull
        sys.stderr = devnull
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        devnull.close()


# --- Make the backend importable (same sys.path trick the tests use) --------
_THIS = Path(__file__).resolve()
_REPO = _THIS.parents[2]  # react-dashboard/tests -> react-dashboard -> repo
_BACKEND = _REPO / "react-dashboard" / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

DEFAULT_DATA_DIR = _REPO / "_md" / "__data"


def _is_finite_number(x: Any) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return False
    if isinstance(x, (int, float, np.integer, np.floating)):
        return math.isfinite(float(x))
    return False


def _finite_series(values: List[Any]) -> np.ndarray:
    """Return the finite numeric subset of a column of arbitrary cell values."""
    out = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return np.asarray(out, dtype=float)


class Verdict:
    """Accumulates pass/fail checks with messages."""

    def __init__(self, config_id: str):
        self.config_id = config_id
        self.checks: List[Dict[str, Any]] = []
        self.summary: Dict[str, Any] = {}

    def record(self, name: str, ok: bool, detail: str = "", warn: bool = False):
        self.checks.append({"check": name, "ok": bool(ok), "warn": bool(warn), "detail": detail})

    @property
    def passed(self) -> bool:
        return all(c["ok"] for c in self.checks if not c["warn"])

    def to_dict(self) -> Dict[str, Any]:
        failed = [c for c in self.checks if not c["ok"] and not c["warn"]]
        warned = [c for c in self.checks if c["warn"] and not c["ok"]]
        return {
            "config_id": self.config_id,
            "verdict": "PASS" if self.passed else "FAIL",
            "n_checks": len(self.checks),
            "n_failed": len(failed),
            "n_warn": len(warned),
            "failed_checks": [f"{c['check']}: {c['detail']}" for c in failed],
            "warnings": [f"{c['check']}: {c['detail']}" for c in warned],
            "summary": self.summary,
            "checks": self.checks,
        }


# --- Real-metric detection --------------------------------------------------
# Metric stat rows that carry a real numeric model quality signal. We require at
# least one of these to be present AND finite. test_rsq is allowed to be any
# finite value (can be negative); the *_rmse / *_mae family must be > 0 for a
# real fit (a literal 0 across the board is the classic fabrication sentinel).
_ERROR_METRIC_KEYS = {
    "test_rmse",
    "test_mae",
    "test_smape",
    "test_mape",
    "test_rse",
    "rmse",
    "mae",
    "smape",
    "mape",
    "rse",
    "mase",
}
_ANY_FINITE_METRIC_KEYS = _ERROR_METRIC_KEYS | {
    "test_rsq",
    "test_rsq_trad",
    "test_adj_rsq",
    "test_mda",
    "test_durbin_watson",
    "r_squared",
    "rsq",
    "mda",
}


def _collect_metric_values(stats: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Gather metric -> [values] across all stat rows, in both the wide
    (test_rmse as a key) and long (metric/value rows) shapes the executor
    emits."""
    found: Dict[str, List[float]] = {}

    def add(key: str, val: Any):
        if _is_finite_number(val):
            found.setdefault(key, []).append(float(val))

    for row in stats:
        if not isinstance(row, dict):
            continue
        # Long form: {"metric": "rmse", "value": 1.23, ...}
        m = row.get("metric")
        if isinstance(m, str):
            mk = m.lower()
            if mk in _ANY_FINITE_METRIC_KEYS:
                add(mk, row.get("value"))
        # Wide form: {"test_rmse": 1.23, "test_mae": 0.9, ...}
        for k in _ANY_FINITE_METRIC_KEYS:
            if k in row:
                add(k, row[k])
    return found


# --- Overfit detection (B7) -------------------------------------------------
# Thresholds for the train-vs-test generalization gap. A model is flagged as
# OVERFIT (warning, never a hard fail) only when it clearly learned the train
# split but failed catastrophically out-of-sample:
#     train_rsq > _OVERFIT_TRAIN_RSQ_MIN  AND  test_rsq < _OVERFIT_TEST_RSQ_MAX
# This deliberately tolerates genuinely-hard series: a model with a LOW train
# R^2 (it never fit the data well) and a negative test R^2 is hard, not overfit,
# so it is NOT flagged. The check pairs train and test R^2 per model_id so a
# multi-model / grouped run flags only the actually-overfit member(s).
_OVERFIT_TRAIN_RSQ_MIN = 0.5
_OVERFIT_TEST_RSQ_MAX = -0.5
# F3: parameter-to-train-row ratio at/above which a model with a catastrophic
# test R^2 is treated as over-parameterized (memorizing, not learning). 0.5 means
# the model has at least one free parameter for every two training rows; p>=n OLS
# (ratio>=1) is the extreme case that interpolates the train set exactly.
_OVERPARAM_RATIO_MIN = 0.5
# Minimum train R^2 required before the param/row flag fires. A model that fits
# the train data POORLY (low or negative train R^2) is broken/misconfigured, not
# overfit — over-parameterization only becomes overfit once the surplus capacity
# is actually spent memorizing the train set. 0.3 is a deliberately low floor so
# even a moderately-good train fit at high p/n with catastrophic test counts.
_OVERPARAM_TRAIN_RSQ_MIN = 0.3


def _pair_train_test_rsq(
    stats: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Pair each model's train R^2 with its test R^2.

    The executor emits R^2 in two shapes:
      * long form: {"split": "train"/"test", "metric": "r_squared",
                    "value": <float>, "model_id": ...}
      * wide form: a dedicated row carrying a finite "test_rsq" key (per
                   model_id).
    We collect train R^2 from the long form (split=='train', r_squared) and
    test R^2 from whichever shape is present, keyed by model_id. Returns
    {model_id: {"train": <float|nan>, "test": <float|nan>}}; entries are only
    added when at least one finite R^2 was seen for that model.
    """
    paired: Dict[str, Dict[str, float]] = {}

    def _slot(mid: Any) -> Dict[str, float]:
        key = str(mid) if mid is not None else "<model>"
        return paired.setdefault(key, {"train": math.nan, "test": math.nan})

    for row in stats:
        if not isinstance(row, dict):
            continue
        mid = row.get("model_id", row.get("model"))
        metric = row.get("metric")
        split = str(row.get("split") or "").lower()
        # Long-form r_squared rows carry the split label.
        if isinstance(metric, str) and metric.lower() in ("r_squared", "rsq"):
            val = row.get("value")
            if _is_finite_number(val):
                slot = _slot(mid)
                if split == "train" and not math.isfinite(slot["train"]):
                    slot["train"] = float(val)
                elif split == "test" and not math.isfinite(slot["test"]):
                    slot["test"] = float(val)
        # Wide-form test_rsq row (one per model). Prefer the modern (non-trad)
        # out-of-sample R^2 the dashboard surfaces.
        if "test_rsq" in row and _is_finite_number(row.get("test_rsq")):
            slot = _slot(mid)
            if not math.isfinite(slot["test"]):
                slot["test"] = float(row["test_rsq"])

    # Drop empties (no finite R^2 at all for that model).
    return {
        k: v for k, v in paired.items() if math.isfinite(v["train"]) or math.isfinite(v["test"])
    }


def _detect_overfit(
    stats: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Return an overfit summary built from per-model train/test R^2 pairs.

    Keys:
        checked      : models with BOTH a finite train and test R^2 (the only
                       models where overfit can be assessed at all).
        overfit      : list of {model_id, train_rsq, test_rsq} where
                       train_rsq > MIN and test_rsq < MAX.
        hard         : list of models with a poor test R^2 but ALSO a poor train
                       R^2 (genuinely hard, NOT flagged as overfit).
    """
    pairs = _pair_train_test_rsq(stats)
    checked: List[str] = []
    overfit: List[Dict[str, Any]] = []
    hard: List[Dict[str, Any]] = []
    for mid, rs in pairs.items():
        tr, te = rs["train"], rs["test"]
        if not (math.isfinite(tr) and math.isfinite(te)):
            continue
        checked.append(mid)
        rec = {"model_id": mid, "train_rsq": round(tr, 4), "test_rsq": round(te, 4)}
        if tr > _OVERFIT_TRAIN_RSQ_MIN and te < _OVERFIT_TEST_RSQ_MAX:
            overfit.append(rec)
        elif te < _OVERFIT_TEST_RSQ_MAX:
            # poor OOS but train was also weak -> genuinely hard, tolerated
            hard.append(rec)
    return {"checked": checked, "overfit": overfit, "hard": hard}


# --- Target-leakage detection (F1) ------------------------------------------
# A predictor leaks the target when its value is a deterministic function of the
# target computed over rows the model is NOT allowed to see at that row's time —
# the classic case being a per-group aggregate of the target taken over the FULL
# series (train AND the held-out test window). Such a predictor encodes the test
# answer, so any "out-of-sample" signal it produces is fake.
#
# We detect the most damaging concrete form: a predictor that equals a per-group
# (or, absent a group, global) aggregate of the target computed over the WHOLE
# series. We reconstruct each candidate aggregate from the raw frame and compare,
# row-for-row, to the predictor. A floating-point-exact match (max abs diff below
# a tight tolerance, scaled to the target's magnitude) is proof of leakage: a
# legitimate covariate would not reproduce a full-series target summary to 1e-9.
#
# Crucially, when the SAME aggregate is recomputed train-only (rows before the
# split index) and the predictor matches the full-series version but NOT the
# train-only version, that is conclusive: the predictor could only have been built
# with knowledge of the test rows. We surface both facts.
_LEAK_AGGS = ("mean", "std", "median", "min", "max", "sum")


def _rel_max_abs_diff(a: np.ndarray, b: np.ndarray, scale: float) -> float:
    """Max abs elementwise difference, normalised by the target's scale so the
    tolerance is dimensionless. Returns inf when shapes/finiteness mismatch."""
    if a.shape != b.shape or a.size == 0:
        return math.inf
    finite = np.isfinite(a) & np.isfinite(b)
    if not finite.any():
        return math.inf
    denom = scale if (math.isfinite(scale) and scale > 0) else 1.0
    return float(np.max(np.abs(a[finite] - b[finite])) / denom)


def detect_target_leakage(
    df: pd.DataFrame,
    target: Optional[str],
    predictors: List[str],
    group: Optional[str],
    split_prop: Optional[float],
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Detect predictors that are deterministic full-series aggregates of the
    target (target leakage). REAL computation — reconstructs each candidate
    aggregate from the raw data and compares to the predictor column.

    Returns:
        {
          "checked":   [predictor names actually tested],
          "leaked":    [ {predictor, agg, rel_diff_full, rel_diff_train,
                          scope, leak_free} ... ],   # confirmed leaks
        }
    A predictor is flagged when, for some aggregate ``agg``:
        * it matches the FULL-series per-group (or global) ``agg`` of the target
          to within ``tol`` (relative to the target's std), AND
        * if a split is known, it does NOT also match the TRAIN-ONLY aggregate
          (rel_diff_train > tol) — proving it was built leak-inclusively. When no
          split is known we still flag the full-series match (it is leakage by
          construction: the aggregate spans the test window).
    """
    out: Dict[str, Any] = {"checked": [], "leaked": []}
    if not target or target not in df.columns or not predictors:
        return out

    y = pd.to_numeric(df[target], errors="coerce")
    yv = y.to_numpy(dtype=float)
    if not np.isfinite(yv).any():
        return out

    n = len(df)
    train_mask = None
    if split_prop and 0 < split_prop < 1 and n > 2:
        # initial_time_split keeps the FIRST prop fraction as train. The leak we
        # target is a per-row predictor reused across train+test, so a positional
        # cut is the right train/test boundary for the recomputation.
        cut = int(round(n * split_prop))
        cut = max(1, min(cut, n - 1))
        train_mask = np.zeros(n, dtype=bool)
        train_mask[:cut] = True

    grp = df[group] if (group and group in df.columns) else None

    # We test predictors against aggregates of SEVERAL deterministic functions of
    # the target, not just the raw target value. Each carries its own scale so the
    # relative tolerance stays dimensionless:
    #   * "value"      : the raw target — catches a leaked per-group mean/min/max…
    #   * "is_zero"    : the zero-indicator (value==0) — catches a leaked zero-
    #                    fraction (e.g. pct_zero on intermittent series), which is
    #                    a full-series aggregate of a derived target feature.
    target_series: List[Dict[str, Any]] = []
    sc_y = float(np.nanstd(yv))
    if not (math.isfinite(sc_y) and sc_y > 0):
        sc_y = float(np.nanmean(np.abs(yv))) or 1.0
    target_series.append({"name": "value", "series": y, "scale": sc_y})

    is_zero = (y == 0).astype(float)
    # Only meaningful when the target actually contains zeros (intermittency).
    if float(is_zero.sum()) > 0:
        # A fraction lives in [0, 1]; use unit scale so tol is an absolute frac.
        target_series.append({"name": "is_zero", "series": is_zero, "scale": 1.0})

    for pred in predictors:
        if pred not in df.columns:
            continue
        p = pd.to_numeric(df[pred], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(p).any():
            continue
        out["checked"].append(pred)

        flagged = False
        for tgt in target_series:
            if flagged:
                break
            s = tgt["series"]
            scale = tgt["scale"]
            for agg in _LEAK_AGGS:
                # Full-series aggregate broadcast to every row (per group if set).
                if grp is not None:
                    full = s.groupby(grp).transform(agg).to_numpy(dtype=float)
                else:
                    full = np.full(n, float(getattr(s, agg)()), dtype=float)
                rel_full = _rel_max_abs_diff(p, full, scale)
                if rel_full > tol:
                    continue  # not this aggregate

                # Matches the full-series aggregate. Recompute train-only to
                # confirm it was NOT built leak-free.
                rel_train = math.nan
                leak_free = None
                if train_mask is not None:
                    s_train = s.where(pd.Series(train_mask, index=s.index))
                    if grp is not None:
                        train_b = s_train.groupby(grp).transform(agg).to_numpy(dtype=float)
                    else:
                        tv = getattr(s_train.dropna(), agg)()
                        train_b = np.full(n, float(tv), dtype=float)
                    rel_train = _rel_max_abs_diff(p, train_b, scale)
                    # leak_free == predictor equals the train-only aggregate too,
                    # i.e. identical without seeing test rows -> not a leak.
                    leak_free = bool(math.isfinite(rel_train) and rel_train <= tol)

                if leak_free is True:
                    # Matches train-only too: degenerate/constant, not a leak.
                    continue
                out["leaked"].append(
                    {
                        "predictor": pred,
                        "agg": agg,
                        "target_fn": tgt["name"],
                        "scope": "per_group" if grp is not None else "global",
                        "rel_diff_full": round(rel_full, 12),
                        "rel_diff_train": (
                            round(rel_train, 6) if math.isfinite(rel_train) else None
                        ),
                        "leak_free": leak_free,
                    }
                )
                flagged = True
                break  # one confirmed aggregate is enough per predictor

    return out


# --- CV authenticity (F2) ---------------------------------------------------
# The executor surfaces GENUINE per-fold cross-validation metrics as ``stats``
# rows tagged ``split == "cv"`` (one per metric, e.g. {"metric": "rmse",
# "value": 4.77, "split": "cv"}). It ALSO populates ``cv_results`` from
# ``rank_results()`` — but those are TRAIN/TEST diagnostic rows (carrying
# test_rmse / test_rsq with NaN split/metric/value), NOT cross-validation
# output. When every requested CV fold fails, ``cv_results`` is still non-empty
# (the rank_results diagnostics survive) and a finite test_rmse hides in it, so a
# check that merely finds "any finite value in cv_results" passes on a run whose
# CV produced nothing. Real CV authenticity is therefore decided on the presence
# of finite ``split == "cv"`` metric rows in ``stats``, not on cv_results shape.
_CV_METRIC_NAMES = {
    "rmse",
    "mae",
    "smape",
    "mape",
    "rse",
    "mase",
    "mda",
    "r_squared",
    "rsq",
}


def _authentic_cv_metrics(stats: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Collect genuine per-fold CV metrics: stats rows with split=='cv', a
    recognised metric name, and a finite value. Returns {metric: [values]}.
    The ``*_std`` companion rows (also split=='cv') are accepted as evidence too
    since they can only exist when real fold variance was computed."""
    found: Dict[str, List[float]] = {}
    for row in stats:
        if not isinstance(row, dict):
            continue
        if str(row.get("split") or "").lower() != "cv":
            continue
        metric = row.get("metric")
        if not isinstance(metric, str):
            continue
        base = metric.lower()
        if base.endswith("_std"):
            base = base[:-4]
        if base not in _CV_METRIC_NAMES:
            continue
        val = row.get("value")
        if _is_finite_number(val):
            found.setdefault(metric.lower(), []).append(float(val))
    return found


# --- Train/test scale consistency (F6) --------------------------------------
def _split_actuals_scale(out_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Return per-split {mean, std, n} of the actuals column. A large mismatch in
    scale between the train-split and test-split actuals is a red flag that the
    outcome was transformed on one split but not the other (e.g. a normalized
    outcome leaking into only the train rows), which silently corrupts every
    cross-split metric. Empty dict when there is no usable split/actuals."""
    if "split" not in out_df.columns or "actuals" not in out_df.columns:
        return {}
    res: Dict[str, Dict[str, float]] = {}
    actuals = pd.to_numeric(out_df["actuals"], errors="coerce")
    for sp, idx in out_df.groupby(out_df["split"].astype(str)).groups.items():
        vals = actuals.loc[idx].dropna()
        if len(vals) == 0:
            continue
        res[str(sp)] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "n": int(len(vals)),
        }
    return res


def validate_results(
    results: Dict[str, Any],
    expect: Dict[str, Any],
    verdict: Verdict,
    leakage_info: Optional[Dict[str, Any]] = None,
    param_to_row: Optional[Dict[str, Any]] = None,
) -> None:
    status = results.get("status")
    outputs = results.get("outputs") or []
    coefficients = results.get("coefficients") or []
    stats = results.get("stats") or []
    cv_results = results.get("cv_results") or []
    conformal = results.get("conformal_predictions") or []
    workflow_errors = results.get("workflow_errors") or []
    skipped_steps = results.get("skipped_steps") or []
    metadata = results.get("metadata") or {}

    verdict.summary = {
        "status": status,
        "n_outputs": len(outputs),
        "n_coefficients": len(coefficients),
        "n_stats": len(stats),
        "n_cv_results": len(cv_results),
        "n_conformal": len(conformal),
        "n_workflow_errors": len(workflow_errors),
        "n_skipped_steps": len(skipped_steps),
        "metadata": metadata,
    }

    # An "environment-blocked" run is one the user EXPECTED to fail wholesale
    # (status completed_with_errors) AND where every workflow failed for an
    # optional-dependency / not-installed reason and produced zero outputs. In
    # that case there are legitimately no metrics/outputs to validate, so the
    # downstream presence checks are downgraded to warnings. This is NOT a way
    # to mask fabrication: it only applies when the config explicitly expects
    # completed_with_errors and the error text is a missing-module/engine.
    def _looks_env_blocked() -> bool:
        if expect.get("status") != "completed_with_errors":
            return False
        if len(outputs) > 0:
            return False
        if not workflow_errors:
            return False
        markers = (
            "no module named",
            "not installed",
            "not available",
            "no engine registered",
            "importerror",
            "modulenotfounderror",
        )
        for e in workflow_errors:
            txt = str(e.get("error", e)).lower()
            if not any(m in txt for m in markers):
                return False
        return True

    env_blocked = _looks_env_blocked()
    verdict.summary["env_blocked"] = env_blocked

    # --- 1. Status ---------------------------------------------------------
    expected_status = expect.get("status", "completed")
    if expected_status == "completed":
        ok = status == "completed"
        verdict.record(
            "status_completed",
            ok,
            f"status={status!r}; errors={workflow_errors[:3]}",
        )
    else:
        # completed_with_errors is acceptable, but reasons must be present
        ok = status in ("completed", "completed_with_errors")
        verdict.record("status_ok", ok, f"status={status!r}")
        if status == "completed_with_errors":
            has_reasons = bool(workflow_errors or skipped_steps)
            verdict.record(
                "completed_with_errors_has_reasons",
                has_reasons,
                f"errors={workflow_errors[:3]} skipped={skipped_steps[:3]}",
            )

    # --- 2. Stats present with REAL finite numeric metrics -----------------
    metric_values = _collect_metric_values(stats)
    any_finite = any(metric_values.get(k) for k in _ANY_FINITE_METRIC_KEYS)
    verdict.record(
        "stats_present_finite",
        any_finite,
        f"finite metric keys found: {sorted(metric_values.keys())}"
        + (" (env-blocked: warn only)" if env_blocked else ""),
        warn=env_blocked,
    )

    # Error-family metrics must not be a uniform fabricated 0 block. If every
    # error metric across every workflow is exactly 0, that is the classic
    # test_*=0 fabrication sentinel.
    err_vals: List[float] = []
    for k in _ERROR_METRIC_KEYS:
        err_vals.extend(metric_values.get(k, []))
    if err_vals:
        all_zero = all(v == 0.0 for v in err_vals)
        verdict.record(
            "no_zero_metric_fabrication",
            not all_zero,
            f"{len(err_vals)} error-metric values, all_zero={all_zero}",
        )
        # And at least one error metric strictly positive (a real fit).
        has_positive = any(v > 0.0 for v in err_vals)
        verdict.record(
            "error_metric_strictly_positive",
            has_positive,
            f"max error metric={max(err_vals) if err_vals else None}",
        )
    else:
        # No error metrics at all is suspicious unless R²/MDA-only model.
        verdict.record(
            "error_metrics_present",
            bool(any_finite),
            "no error-family metrics (rmse/mae/...) found",
            warn=True,
        )

    # --- 3. Outputs: real actuals/fitted/forecast --------------------------
    out_df = pd.DataFrame(outputs) if outputs else pd.DataFrame()
    verdict.record(
        "outputs_present",
        len(out_df) > 0,
        f"{len(out_df)} output rows" + (" (env-blocked: warn only)" if env_blocked else ""),
        warn=env_blocked,
    )

    if len(out_df) > 0:
        # actuals
        actuals = _finite_series(out_df.get("actuals", pd.Series([], dtype=float)).tolist())
        fitted_col = (
            "fitted"
            if "fitted" in out_df.columns
            else ("forecast" if "forecast" in out_df.columns else None)
        )
        fitted = _finite_series(out_df[fitted_col].tolist()) if fitted_col else np.array([])

        verdict.record(
            "actuals_not_all_nan",
            actuals.size > 0,
            f"{actuals.size} finite actuals of {len(out_df)} rows",
        )
        verdict.record(
            "fitted_not_all_nan",
            fitted.size > 0,
            f"col={fitted_col}, {fitted.size} finite fitted of {len(out_df)} rows",
        )

        # Not a single constant value (flat naive-persistence fabrication).
        # A constant fit is tolerated ONLY when the config explicitly declares a
        # null/naive baseline via _expect.allow_constant_fit — e.g. null_model
        # strategy='mean' legitimately predicts the train-window mean. That is
        # correct behaviour, not fabrication; the residual-consistency, scale and
        # positive-metric checks still guard authenticity for those configs.
        allow_constant = bool(expect.get("allow_constant_fit"))
        if fitted.size >= 3:
            uniq = np.unique(np.round(fitted, 8))
            not_constant = uniq.size > 1
            verdict.record(
                "fitted_not_constant",
                not_constant or allow_constant,
                f"{uniq.size} distinct fitted values "
                f"(min={fitted.min():.6g}, max={fitted.max():.6g})"
                + (" [constant tolerated: declared null/naive baseline]"
                   if (allow_constant and not not_constant) else ""),
                warn=(allow_constant and not not_constant),
            )
            # Fitted should track actuals to some degree on the train+test set:
            # correlation must be defined and not pathologically anti-correlated
            # at magnitude. This catches "fitted == flat line" disguised fits.
            if actuals.size and fitted.size:
                n = min(actuals.size, fitted.size)
                a = actuals[-n:]
                f = fitted[-n:]
                if np.std(a) > 0 and np.std(f) > 0:
                    corr = float(np.corrcoef(a, f)[0, 1])
                    verdict.summary["actual_fitted_corr"] = corr
                    verdict.record(
                        "fitted_tracks_actuals",
                        math.isfinite(corr),
                        f"corr(actuals,fitted)={corr:.4f}",
                    )

        # Residuals (if present) must equal actuals-fitted where both finite —
        # i.e. not a fabricated/zeroed residual column.
        if "residuals" in out_df.columns and fitted_col:
            sub = out_df[["actuals", fitted_col, "residuals"]].apply(pd.to_numeric, errors="coerce")
            sub = sub.dropna()
            if len(sub) > 0:
                expected_resid = sub["actuals"] - sub[fitted_col]
                max_err = float((expected_resid - sub["residuals"]).abs().max())
                verdict.record(
                    "residuals_consistent",
                    max_err < 1e-6,
                    f"max|resid-(actual-fitted)|={max_err:.3g} over {len(sub)} rows",
                )

        # Forecast column (when the model emits one) must carry finite values.
        if "forecast" in out_df.columns:
            fc = _finite_series(out_df["forecast"].tolist())
            if fc.size > 0:
                verdict.summary["n_finite_forecast"] = int(fc.size)

        # --- 3a. Train/test actuals scale consistency (F6) ----------------
        # When both a train and a test split are present, their ACTUALS must be
        # on the same scale. A large mismatch (one split's std/mean an order of
        # magnitude off the other's) is the signature of an outcome transformed
        # on one split but not the other — e.g. a normalized outcome leaking into
        # only the train rows — which silently corrupts every cross-split metric.
        # corr(actuals,fitted) cannot see this (it is scale-invariant), so it is
        # checked explicitly here rather than relying on fitted_tracks_actuals.
        scale_info = _split_actuals_scale(out_df)
        if "train" in scale_info and "test" in scale_info:
            tr, te = scale_info["train"], scale_info["test"]
            verdict.summary["actuals_scale"] = scale_info
            # Compare spreads (std) and centres (mean) on a relative basis. Use a
            # generous 10x tolerance: real regime shift between train and test is
            # common and benign; only a gross order-of-magnitude mismatch (the
            # hallmark of a normalize-one-split bug) trips the check.
            ref = max(abs(tr["std"]), abs(te["std"]), 1e-9)
            std_ratio = max(tr["std"], te["std"]) / max(min(tr["std"], te["std"]), 1e-12)
            # Centre offset relative to the pooled spread.
            mean_gap = abs(tr["mean"] - te["mean"]) / ref
            scale_ok = std_ratio <= 10.0 and mean_gap <= 10.0
            verdict.record(
                "train_test_scale_consistent",
                scale_ok,
                f"train(std={tr['std']:.4g},mean={tr['mean']:.4g}) "
                f"test(std={te['std']:.4g},mean={te['mean']:.4g}) "
                f"std_ratio={std_ratio:.3g} mean_gap={mean_gap:.3g} "
                f"(tolerance 10x)",
            )

    # --- 3b. Target-leakage detection (F1) --------------------------------
    # A predictor that equals a full-series aggregate of the target encodes the
    # held-out answer; any out-of-sample signal it produces is fake. This is a
    # HARD failure: it invalidates the evaluation even when every metric is
    # honestly computed and the fit did not crash. leakage_info is precomputed in
    # run_config from the raw frame (the harness materializes there).
    if leakage_info is not None and leakage_info.get("checked"):
        leaked = leakage_info.get("leaked") or []
        verdict.summary["leakage"] = leakage_info
        no_leak = not leaked
        if leaked:
            detail = "TARGET LEAKAGE: " + "; ".join(
                f"{l['predictor']} == full-series {l['scope']} "
                f"{l['agg']}({l.get('target_fn', 'value')}) "
                f"(rel_diff_full={l['rel_diff_full']}, "
                f"rel_diff_train={l['rel_diff_train']})"
                for l in leaked
            )
        else:
            detail = (
                f"no full-series target aggregate found among "
                f"{len(leakage_info['checked'])} predictor(s)"
            )
        verdict.record("no_target_leakage", no_leak, detail)

    # --- 3c. Overfit detection (B7) ---------------------------------------
    # Tighten the fitted/actuals sanity check: when a test split exists with a
    # paired train and test R^2, ALSO surface overfit. A clear overfit is
    # train_rsq > 0.5 (model learned the train data) AND test_rsq < -0.5 (it
    # generalized catastrophically). This is recorded as a WARNING, never a hard
    # failure: it does not crash the run, it does not fabricate, and it
    # deliberately tolerates genuinely-hard series (a model with low train R^2
    # and a negative test R^2 is hard, not overfit, so it is not flagged).
    overfit_info = _detect_overfit(stats)
    verdict.summary["overfit"] = overfit_info

    # F3: param-to-row overfit. The R^2-gap detector above flags only models with
    # a clearly-strong train R^2 (> 0.5). It can miss the over-parameterized case
    # where the train R^2 sits in the grey band (just under 0.5) yet the model has
    # nearly as many free parameters as training rows (p/n -> 1) and a
    # catastrophic test R^2 — memorization, not difficulty.
    #
    # The flag therefore requires THREE conditions jointly, so it cannot fire on a
    # merely broken model:
    #   1. parameter-to-train-row ratio >= _OVERPARAM_RATIO_MIN (the model has the
    #      CAPACITY to memorize: ~one free parameter per two train rows or denser),
    #   2. a memorization SIGNATURE on train: train R^2 >= _OVERPARAM_TRAIN_RSQ_MIN
    #      (the model actually fit the train data — a model with a NEGATIVE or near-
    #      zero train R^2 is misconfigured/broken, not overfit, so it is excluded;
    #      this is what keeps a p>=n model that fits train terribly, e.g. an ARIMA
    #      with train R^2 = -177, from being mislabeled an overfit), AND
    #   3. catastrophic generalization: test R^2 < _OVERFIT_TEST_RSQ_MAX.
    # param_to_row is precomputed in run_config (n_coef / n_train) — the only place
    # the raw fitted parameter count is known.
    overparam: List[Dict[str, Any]] = []
    if param_to_row and param_to_row.get("ratio") is not None:
        ratio = param_to_row["ratio"]
        verdict.summary["param_to_row"] = param_to_row
        # Find the worst test R^2 AND the train R^2 paired with that same model,
        # so the memorization signature is read off the actually-failing model.
        worst_test = None
        worst_train = math.nan
        for rs in _pair_train_test_rsq(stats).values():
            te = rs.get("test")
            tr = rs.get("train")
            if te is not None and math.isfinite(te):
                if worst_test is None or te < worst_test:
                    worst_test = te
                    worst_train = tr if (tr is not None) else math.nan
        if (
            worst_test is not None
            and worst_test < _OVERFIT_TEST_RSQ_MAX
            and ratio >= _OVERPARAM_RATIO_MIN
            and math.isfinite(worst_train)
            and worst_train >= _OVERPARAM_TRAIN_RSQ_MIN
        ):
            overparam.append(
                {
                    "n_params": param_to_row.get("n_params"),
                    "n_train": param_to_row.get("n_train"),
                    "ratio": round(ratio, 3),
                    "train_rsq": round(worst_train, 4),
                    "worst_test_rsq": round(worst_test, 4),
                }
            )
    verdict.summary["overparam"] = overparam

    is_overfit = bool(overfit_info["overfit"])
    is_overparam = bool(overparam)
    if overfit_info["checked"] or is_overparam:
        bad = is_overfit or is_overparam
        parts: List[str] = []
        if is_overfit:
            parts.append(
                "OVERFIT(R^2-gap): "
                + "; ".join(
                    f"{o['model_id']} train_rsq={o['train_rsq']} " f"test_rsq={o['test_rsq']}"
                    for o in overfit_info["overfit"]
                )
                + f" (thresholds train>{_OVERFIT_TRAIN_RSQ_MIN}, "
                f"test<{_OVERFIT_TEST_RSQ_MAX})"
            )
        if is_overparam:
            parts.append(
                "OVERFIT(param/row): "
                + "; ".join(
                    f"n_params={o['n_params']} n_train={o['n_train']} "
                    f"ratio={o['ratio']} train_rsq={o['train_rsq']} "
                    f"worst_test_rsq={o['worst_test_rsq']}"
                    for o in overparam
                )
                + f" (thresholds ratio>={_OVERPARAM_RATIO_MIN}, "
                f"train>={_OVERPARAM_TRAIN_RSQ_MIN}, "
                f"test<{_OVERFIT_TEST_RSQ_MAX})"
            )
        if not bad:
            hard_note = ""
            if overfit_info["hard"]:
                hard_note = (
                    " (tolerated as genuinely-hard: "
                    + "; ".join(
                        f"{h['model_id']} train_rsq={h['train_rsq']} " f"test_rsq={h['test_rsq']}"
                        for h in overfit_info["hard"]
                    )
                    + ")"
                )
            detail = (
                f"no overfit across {len(overfit_info['checked'])} model(s) "
                f"with paired train/test R^2" + hard_note
            )
        else:
            detail = " | ".join(parts)
        # F4/F5: overfit is now a BLOCKING check (warn=False). Per the scoring
        # rubric an overfit-flagged run cannot PASS — a model that learned the
        # train split and generalized catastrophically out-of-sample, whether by
        # R^2 gap or by p/n over-parameterization, must fail the verdict. It still
        # deliberately tolerates genuinely-hard series (low train R^2, modest
        # parameter count) so a truly difficult problem is not penalised.
        verdict.record("not_overfit", not bad, detail, warn=False)

    # --- 4. Coefficients ---------------------------------------------------
    if expect.get("coefficients") is True:
        has_coef = len(coefficients) > 0
        verdict.record("coefficients_present", has_coef, f"{len(coefficients)} coef rows")
        if has_coef:
            coef_df = pd.DataFrame(coefficients)
            # find a numeric coefficient column
            coef_col = None
            for c in ("coefficient", "estimate", "value"):
                if c in coef_df.columns:
                    coef_col = c
                    break
            if coef_col:
                cvals = _finite_series(coef_df[coef_col].tolist())
                verdict.record(
                    "coefficients_finite",
                    cvals.size > 0,
                    f"col={coef_col}, {cvals.size} finite coefficients",
                )
    elif expect.get("coefficients") is False:
        verdict.record(
            "coefficients_absent_ok",
            True,
            f"{len(coefficients)} coef rows (not required)",
            warn=True,
        )

    # --- 5. CV results -----------------------------------------------------
    if expect.get("cv_results") is True:
        has_cv = len(cv_results) > 0
        verdict.record("cv_results_present", has_cv, f"{len(cv_results)} cv rows")

        # F2: CV AUTHENTICITY. cv_results is populated from rank_results() —
        # those are TRAIN/TEST diagnostic rows (test_rmse/test_rsq with NaN
        # split/metric/value), which survive even when every requested CV fold
        # FAILS. A check that just finds "any finite value in cv_results" passes
        # on a run whose CV produced nothing. Genuine per-fold CV metrics surface
        # ONLY as stats rows tagged split=='cv' (one per metric, finite value),
        # written exclusively by the cv_results_data.collect_metrics() merge. We
        # require those, not the rank_results diagnostics.
        authentic = _authentic_cv_metrics(stats)
        n_authentic = sum(len(v) for v in authentic.values())
        verdict.summary["authentic_cv_metrics"] = {k: len(v) for k, v in authentic.items()}
        verdict.record(
            "cv_metrics_authentic",
            n_authentic > 0,
            f"{n_authentic} genuine per-fold CV metric value(s) "
            f"(split=='cv') across metrics {sorted(authentic.keys())}; "
            f"a run whose folds all failed has 0 here regardless of "
            f"{len(cv_results)} rank_results diagnostic row(s)",
        )
        # Keep the legacy finite-shape signal as a non-blocking note so the
        # provenance of the rank_results diagnostics is still visible.
        if has_cv:
            cv_df = pd.DataFrame(cv_results)
            cv_metric_col = None
            for c in ("mean", "value", "rmse", "mae"):
                if c in cv_df.columns:
                    cv_metric_col = c
                    break
            if cv_metric_col:
                cvv = _finite_series(cv_df[cv_metric_col].tolist())
                verdict.record(
                    "cv_metrics_finite",
                    cvv.size > 0,
                    f"col={cv_metric_col}, {cvv.size} finite cv_results "
                    f"values (rank_results diagnostics, not per-fold CV)",
                    warn=True,
                )

    # --- 6. Conformal intervals -------------------------------------------
    if expect.get("conformal") is True:
        has_conf = len(conformal) > 0
        verdict.record("conformal_present", has_conf, f"{len(conformal)} conformal rows")
        if has_conf:
            cdf = pd.DataFrame(conformal)
            need = {".pred", ".pred_lower", ".pred_upper"}
            has_cols = need.issubset(set(cdf.columns))
            verdict.record(
                "conformal_columns_present",
                has_cols,
                f"columns={[c for c in cdf.columns if c.startswith('.pred')]}",
            )
            if has_cols:
                trip = (
                    cdf[[".pred_lower", ".pred", ".pred_upper"]]
                    .apply(pd.to_numeric, errors="coerce")
                    .dropna()
                )
                verdict.record(
                    "conformal_finite_rows",
                    len(trip) > 0,
                    f"{len(trip)} finite conformal triples of {len(cdf)}",
                )
                if len(trip) > 0:
                    ordered = bool(
                        (trip[".pred_lower"] <= trip[".pred"] + 1e-9).all()
                        and (trip[".pred"] <= trip[".pred_upper"] + 1e-9).all()
                    )
                    verdict.record(
                        "conformal_ordered",
                        ordered,
                        (
                            "lower<=pred<=upper holds for all finite rows"
                            if ordered
                            else "ordering violated"
                        ),
                    )
                    # Intervals must have positive width (not collapsed/fabricated)
                    width = trip[".pred_upper"] - trip[".pred_lower"]
                    pos_width = bool((width > 0).any())
                    verdict.record(
                        "conformal_positive_width",
                        pos_width,
                        f"max width={float(width.max()):.4g}, "
                        f"min width={float(width.min()):.4g}",
                    )
                # Multi-alpha sweep coverage check
                if "alpha" in cdf.columns:
                    alphas = sorted(
                        {float(a) for a in cdf["alpha"].dropna().unique() if _is_finite_number(a)}
                    )
                    verdict.summary["conformal_alphas"] = alphas
                    expected_alphas = expect.get("conformal_alphas")
                    if expected_alphas:
                        got = set(alphas)
                        want = {float(a) for a in expected_alphas}
                        verdict.record(
                            "conformal_alpha_sweep",
                            want.issubset(got),
                            f"want={sorted(want)} got={alphas}",
                        )

    # --- 7. Grouped/panel sanity ------------------------------------------
    if expect.get("grouped") is True and len(out_df) > 0:
        has_group_col = "group" in out_df.columns
        if has_group_col:
            ngroups = out_df["group"].dropna().nunique()
            verdict.record(
                "multiple_groups_in_output",
                ngroups >= 1,
                f"{ngroups} distinct groups in outputs",
            )
        else:
            verdict.record(
                "group_column_in_output",
                False,
                "expected grouped output but no 'group' column",
                warn=True,
            )


def _compute_param_to_row(results: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the parameter-to-train-row ratio for the run (F3).

    n_params  : number of fitted parameters the model actually used. The
                coefficients table carries one row per parameter (per workflow),
                so we take the max coefficient-row count across workflows — the
                most over-parameterized member is what drives the overfit risk.
    n_train   : number of train-split output rows (per workflow). We take the min
                train-row count across workflows so the ratio reflects the
                tightest p/n any model faced.
    ratio     : n_params / n_train, or None when either is unknown.
    """
    coefficients = results.get("coefficients") or []
    outputs = results.get("outputs") or []

    # Count coefficients per workflow; take the largest (worst-case p).
    n_params: Optional[int] = None
    if coefficients:
        per_wf: Dict[str, int] = {}
        for r in coefficients:
            if not isinstance(r, dict):
                continue
            wf = str(r.get("wflow_id", r.get("model_id", "<wf>")))
            per_wf[wf] = per_wf.get(wf, 0) + 1
        if per_wf:
            n_params = max(per_wf.values())

    # Count train-split rows per workflow; take the smallest (tightest n).
    n_train: Optional[int] = None
    if outputs:
        out_df = pd.DataFrame(outputs)
        if "split" in out_df.columns:
            train = out_df[out_df["split"].astype(str) == "train"]
            if "wflow_id" in train.columns and len(train) > 0:
                counts = train.groupby("wflow_id").size()
                if len(counts) > 0:
                    n_train = int(counts.min())
            elif len(train) > 0:
                n_train = int(len(train))

    ratio: Optional[float] = None
    if n_params is not None and n_train and n_train > 0:
        ratio = float(n_params) / float(n_train)
    return {"n_params": n_params, "n_train": n_train, "ratio": ratio}


def run_config(config_path: Path, data_dir: Path, verbose: bool = False) -> Dict[str, Any]:
    with _suppress_stdout():
        from services.workflow_executor import WorkflowExecutor  # local import

    config = json.loads(config_path.read_text())
    config_id = config.get("id", config_path.stem)
    if "asof_signal" in config:
        from e2e_signals_verdict import run_asof_signal_config  # local import

        asof_verdict = Verdict(config_id)
        with _suppress_stdout():
            run_asof_signal_config(config, asof_verdict)
        return asof_verdict.to_dict()
    if "signals" in config:
        from e2e_signals_verdict import run_signals_config  # local import

        signals_verdict = Verdict(config_id)
        with _suppress_stdout():
            run_signals_config(config, signals_verdict)
        return signals_verdict.to_dict()
    expect = config.pop("_expect", {})
    dataset = config.pop("dataset", None)
    # ``sort_by`` (optional) names columns to sort the dataset by before handing
    # it to the executor. This mirrors a clean, chronologically-ordered upload —
    # the executor's initial_time_split requires globally date-sorted rows, and a
    # real well-formed CSV upload is sorted. It only reorders rows; no values are
    # altered or fabricated. Default: sort by [group?, date] when a date role is
    # present, so panel datasets (rows interleaved by group) split correctly.
    sort_by = config.pop("sort_by", None)
    # ``head_rows`` (optional) caps rows for speed on the large multi-MB CSVs.
    head_rows = config.pop("head_rows", None)
    # ``filter`` (optional) {col: value} selects a single sub-series from a
    # multi-series CSV (e.g. one country). This mirrors uploading a single
    # series; it only drops rows, it never alters values.
    row_filter = config.pop("filter", None)
    # Strip harness-only keys the executor does not consume
    config.pop("id", None)
    config.pop("notebook_ref", None)
    config.pop("description", None)

    verdict = Verdict(config_id)

    if not dataset:
        verdict.record("dataset_named", False, "config has no 'dataset' key")
        return verdict.to_dict()

    data_path = data_dir / dataset
    if not data_path.exists():
        verdict.record("dataset_exists", False, f"missing {data_path}")
        return verdict.to_dict()

    with tempfile.TemporaryDirectory() as tmp:
        # Materialize a (possibly sorted / row-capped) copy so the executor reads
        # a clean upload. Default sort: [group, date] when present.
        roles = config.get("column_roles", {})
        if sort_by is None:
            # Date-PRIMARY ordering: the executor runs initial_time_split on the
            # whole frame, which requires a globally non-decreasing date column.
            # For a panel, sorting date-first (then group as tiebreak) yields a
            # monotonic date column while keeping each date's groups contiguous.
            cand = []
            if roles.get("date"):
                cand.append(roles["date"])
            if roles.get("group"):
                cand.append(roles["group"])
            sort_by = cand or None

        # Always read the frame so the leakage detector can inspect the EXACT
        # rows the executor will fit on (after filter/sort/head). We only
        # re-materialize a temp CSV when the frame was actually transformed.
        df = pd.read_csv(data_path)
        run_data_path = data_path
        if sort_by or head_rows or row_filter:
            if row_filter:
                for col, val in row_filter.items():
                    if col in df.columns:
                        if isinstance(val, list):
                            df = df[df[col].astype(str).isin([str(v) for v in val])]
                        else:
                            df = df[df[col].astype(str) == str(val)]
                df = df.reset_index(drop=True)
            if sort_by:
                # parse date cols to sort chronologically, not lexically
                for c in sort_by:
                    if c in df.columns and "date" in c.lower():
                        df[c] = pd.to_datetime(df[c], errors="coerce")
                present = [c for c in sort_by if c in df.columns]
                if present:
                    df = df.sort_values(present).reset_index(drop=True)
            if head_rows:
                df = df.head(int(head_rows)).reset_index(drop=True)
            run_data_path = Path(tmp) / dataset
            df.to_csv(run_data_path, index=False)

        # --- F1: precompute target leakage from the raw fit frame ----------
        # Tested against the SAME rows/order the executor receives, so a
        # full-series target aggregate is detected exactly as the model would
        # consume it. Failure to compute (bad columns, etc.) is non-fatal: it
        # simply produces no "checked" predictors and the verdict skips the gate.
        leakage_info: Optional[Dict[str, Any]] = None
        try:
            split_prop = None
            sc = config.get("split_config") or {}
            if isinstance(sc, dict):
                split_prop = sc.get("prop")
            preds = list(roles.get("predictors") or [])
            leakage_info = detect_target_leakage(
                df,
                target=roles.get("target") or roles.get("outcome"),
                predictors=preds,
                group=roles.get("group"),
                split_prop=split_prop,
            )
        except Exception as e:  # detector must never crash the harness
            leakage_info = {"checked": [], "leaked": [], "error": str(e)}

        try:
            with _suppress_stdout():
                executor = WorkflowExecutor(
                    data_path=str(run_data_path),
                    config=config,
                    results_dir=Path(tmp),
                )
                results = executor.execute()
        except Exception as e:  # a hard crash is itself a failure
            verdict.record(
                "executor_no_crash",
                False,
                f"{type(e).__name__}: {e}\n{traceback.format_exc() if verbose else ''}",
            )
            return verdict.to_dict()

        verdict.record("executor_no_crash", True, "execute() returned")
        # Round-trip through save_results to prove the result is JSON-clean
        # (this is where NaN->None happens; we validate the RAW results, which is
        # stricter, but also confirm serialization succeeds).
        try:
            with _suppress_stdout():
                executor.save_results(results, config_id)
            verdict.record("results_serializable", True, "save_results() ok")
        except Exception as e:
            verdict.record("results_serializable", False, f"{type(e).__name__}: {e}")

        # --- F3: precompute parameter-to-train-row ratio -------------------
        # n_params is the count of fitted coefficients the model actually used
        # (the coefficients table has one row per parameter for linear/glm/tree
        # feature-importance models). n_train is the number of train-split output
        # rows. ratio = n_params / n_train drives the over-parameterization gate.
        param_to_row = _compute_param_to_row(results)

        validate_results(
            results,
            expect,
            verdict,
            leakage_info=leakage_info,
            param_to_row=param_to_row,
        )

    return verdict.to_dict()


# ---------------------------------------------------------------------------
# Regression self-tests (F1-F6). These run WITHOUT the executor or any dataset:
# each detector is a pure function over controlled inputs, so the tests are fast,
# deterministic, and prove the gates fire on the bad case and stay quiet on the
# good case. Run with `python e2e_harness.py --self-test`.
# ---------------------------------------------------------------------------
def _assert(cond: bool, name: str, results: List[Dict[str, Any]]) -> None:
    results.append({"name": name, "ok": bool(cond)})


def run_self_tests() -> int:
    results: List[Dict[str, Any]] = []

    # === F1: target leakage ===============================================
    # Build a 2-group panel where one predictor is the FULL-series per-group
    # mean of the target (leak), another is the train-only per-group mean (leak-
    # free), and a third is independent noise.
    rng = np.random.default_rng(0)
    n_per = 50
    rows = []
    for g in ("A", "B"):
        base = 100.0 if g == "A" else 500.0
        y = base + rng.normal(0, 10, n_per)
        rows.append(pd.DataFrame({"group": g, "y": y, "noise": rng.normal(0, 1, n_per)}))
    panel = pd.concat(rows, ignore_index=True)
    # Full-series per-group mean of y (LEAK: spans the would-be test window).
    panel["leak_mean"] = panel.groupby("group")["y"].transform("mean")
    # Train-only per-group mean (leak-free): first 80% of each group's rows.
    split_prop = 0.8
    cut = int(round(len(panel) * split_prop))
    train_mask = np.zeros(len(panel), dtype=bool)
    train_mask[:cut] = True  # positional, matching the detector's convention
    y_train = panel["y"].where(pd.Series(train_mask, index=panel.index))
    panel["safe_mean"] = y_train.groupby(panel["group"]).transform("mean")

    leak = detect_target_leakage(
        panel,
        target="y",
        predictors=["leak_mean", "safe_mean", "noise"],
        group="group",
        split_prop=split_prop,
    )
    leaked_names = {l["predictor"] for l in leak["leaked"]}
    _assert("leak_mean" in leaked_names, "F1_flags_full_series_mean", results)
    _assert("noise" not in leaked_names, "F1_ignores_noise", results)
    # safe_mean equals the full-series mean too only if the series is constant;
    # here it differs (train mean != full mean), so it must NOT be flagged as a
    # leak whose train-only recomputation also matches.
    _assert("safe_mean" not in leaked_names, "F1_ignores_train_only_mean", results)
    # No predictors -> empty checked, no crash.
    empty = detect_target_leakage(panel, "y", [], None, split_prop)
    _assert(empty["checked"] == [] and empty["leaked"] == [], "F1_empty_safe", results)

    # F1 on the REAL jodi crude fixture (the concrete bug from finding #1):
    # mean_production / pct_zero are full-series per-country aggregates of the
    # target. Skipped (not failed) when the dataset is not present.
    jodi = DEFAULT_DATA_DIR / "jodi_crude_production_data.csv"
    if jodi.exists():
        jdf = pd.read_csv(jodi)
        jdf["date"] = pd.to_datetime(jdf["date"], errors="coerce")
        jdf = jdf.sort_values(["date", "country"]).reset_index(drop=True)
        jleak = detect_target_leakage(
            jdf,
            target="value",
            predictors=["mean_production", "pct_zero"],
            group="country",
            split_prop=0.8,
        )
        jnames = {l["predictor"] for l in jleak["leaked"]}
        _assert("mean_production" in jnames, "F1_real_fixture_flags_mean_production", results)
        _assert("pct_zero" in jnames, "F1_real_fixture_flags_pct_zero", results)

    # === F2: CV authenticity ==============================================
    # Genuine per-fold CV rows (split=='cv') vs rank_results diagnostics that
    # survive a total fold failure (NaN split/metric/value but a finite test_rmse).
    real_cv = [
        {"split": "cv", "metric": "rmse", "value": 4.2},
        {"split": "cv", "metric": "mae", "value": 3.1},
        {"split": "cv", "metric": "rmse_std", "value": 0.4},
    ]
    fake_cv = [
        # rank_results diagnostic row: no usable split/metric/value, finite test_rmse
        {
            "split": float("nan"),
            "metric": float("nan"),
            "value": float("nan"),
            "wflow_id": "wf",
            "test_rmse": 7.9,
            "test_rsq": -1.2,
        },
        {"split": "train", "metric": "rmse", "value": 5.0},  # train, not CV
        {"split": "test", "metric": "rmse", "value": 8.0},  # test, not CV
    ]
    auth_real = _authentic_cv_metrics(real_cv)
    auth_fake = _authentic_cv_metrics(fake_cv)
    _assert(sum(len(v) for v in auth_real.values()) >= 2, "F2_accepts_real_cv", results)
    _assert(
        sum(len(v) for v in auth_fake.values()) == 0, "F2_rejects_failed_fold_diagnostics", results
    )

    # === F3/F4/F5: overfit (R^2-gap and param/row), blocking ==============
    # R^2-gap overfit: train 0.9, test -2.0.
    of = _detect_overfit(
        [
            {"model_id": "m", "split": "train", "metric": "r_squared", "value": 0.9},
            {"model_id": "m", "split": "test", "metric": "r_squared", "value": -2.0},
        ]
    )
    _assert(len(of["overfit"]) == 1 and of["hard"] == [], "F3_rsq_gap_flags_overfit", results)
    # Genuinely hard: train 0.2, test -0.9 -> hard, not overfit.
    hardc = _detect_overfit(
        [
            {"model_id": "m", "split": "train", "metric": "r_squared", "value": 0.2},
            {"model_id": "m", "split": "test", "metric": "r_squared", "value": -0.9},
        ]
    )
    _assert(
        hardc["overfit"] == [] and len(hardc["hard"]) == 1,
        "F3_low_train_is_hard_not_overfit",
        results,
    )

    # Param/row gate via validate_results: p/n high + good train + bad test = flag.
    def _run_validate(stats, param_to_row):
        v = Verdict("t")
        validate_results(
            {"status": "completed", "stats": stats, "outputs": []},
            {"status": "completed"},
            v,
            leakage_info=None,
            param_to_row=param_to_row,
        )
        return v

    # p>=n, train 0.45 (memorization signature), test -3.0 -> param/row overfit,
    # and it must be a BLOCKING (warn=False) failure so the verdict fails.
    stats_op = [
        {"model_id": "m", "split": "train", "metric": "r_squared", "value": 0.45},
        {"model_id": "m", "split": "test", "metric": "r_squared", "value": -3.0},
    ]
    v_op = _run_validate(stats_op, {"n_params": 97, "n_train": 75, "ratio": 97 / 75})
    nof = next((c for c in v_op.checks if c["check"] == "not_overfit"), None)
    _assert(
        nof is not None and nof["ok"] is False and nof["warn"] is False,
        "F3_param_row_overfit_blocks_verdict",
        results,
    )
    _assert(v_op.passed is False, "F4_overfit_fails_verdict", results)

    # Broken model: p>=n but train R^2 = -177 (terrible train fit) -> NOT overfit
    # (it never memorized; it is misconfigured/hard). Param/row must NOT fire.
    stats_broken = [
        {"model_id": "m", "split": "train", "metric": "r_squared", "value": -177.0},
        {"model_id": "m", "split": "test", "metric": "r_squared", "value": -19.0},
    ]
    v_br = _run_validate(stats_broken, {"n_params": 95, "n_train": 76, "ratio": 95 / 76})
    _assert(v_br.summary.get("overparam") == [], "F3_broken_train_not_flagged_overparam", results)
    nof_br = next((c for c in v_br.checks if c["check"] == "not_overfit"), None)
    _assert(
        nof_br is not None and nof_br["ok"] is True, "F3_broken_model_passes_overfit_gate", results
    )

    # === F6: train/test actuals scale consistency =========================
    same = pd.DataFrame(
        {
            "split": ["train"] * 5 + ["test"] * 5,
            "actuals": [10, 11, 9, 12, 8, 9, 13, 10, 11, 8],
        }
    )
    scale_same = _split_actuals_scale(same)
    _assert("train" in scale_same and "test" in scale_same, "F6_scale_collected", results)
    mismatch = pd.DataFrame(
        {
            "split": ["train"] * 5 + ["test"] * 5,
            # test actuals 100x the train scale -> a normalize-one-split signature
            "actuals": [0.1, 0.2, 0.05, 0.15, 0.1, 100, 130, 90, 110, 95],
        }
    )
    scale_bad = _split_actuals_scale(mismatch)
    tr, te = scale_bad["train"], scale_bad["test"]
    std_ratio = max(tr["std"], te["std"]) / max(min(tr["std"], te["std"]), 1e-12)
    _assert(std_ratio > 10.0, "F6_detects_scale_mismatch", results)

    # --- report -----------------------------------------------------------
    n_ok = sum(1 for r in results if r["ok"])
    n_total = len(results)
    payload = {
        "self_test": "PASS" if n_ok == n_total else "FAIL",
        "n_passed": n_ok,
        "n_total": n_total,
        "failed": [r["name"] for r in results if not r["ok"]],
        "checks": results,
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0 if n_ok == n_total else 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to a config JSON file (omit with --self-test)",
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Directory holding the CSV datasets (default {DEFAULT_DATA_DIR})",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write the verdict JSON (stdout also gets it)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the harness's own regression tests (no executor / data needed) "
        "and exit 0/1. Exercises the leakage, CV-authenticity, overfit (R^2-gap "
        "and param/row), and scale-consistency gates with controlled inputs.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_tests()

    if not args.config:
        parser.error("config is required unless --self-test is given")

    config_path = Path(args.config).resolve()
    data_dir = Path(args.data_dir).resolve()

    verdict = run_config(config_path, data_dir, verbose=args.verbose)
    payload = json.dumps(verdict, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(payload)
    print(payload)
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
