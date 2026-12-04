"""Conformal inference helpers for WorkflowFit.

Adaptive conformal inference (Gibbs & Candes) lives here so
``WorkflowFit.conformal_predict(method='aci')`` and
``NestedWorkflowFit.conformal_predict(method='aci')`` share one implementation.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from py_workflows.history_bake import bake_with_history, recipe_needs_history


def conformal_outcome_drop_columns(
    data: pd.DataFrame,
    *,
    recipe_prepped_without_outcome: bool,
    outcome_col: Optional[str],
) -> List[str]:
    """Columns to strip before bake when the recipe was prepped without y.

    Per-group recipes are prepped on predictors only. Baking the outcome
    through those steps (e.g. normalize) would contaminate it. Formula
    preprocessors and standard (outcome-included) recipes return ``[]``.
    """
    if not recipe_prepped_without_outcome:
        return []
    if outcome_col and outcome_col in data.columns:
        return [outcome_col]
    return []


def preprocess_conformal_frame(
    pre: Any,
    data: pd.DataFrame,
    *,
    raw_training_data: Optional[pd.DataFrame] = None,
    drop_columns: Optional[List[str]] = None,
    preserve_new_rows: bool = False,
) -> pd.DataFrame:
    """Apply the fitted preprocessor to a conformal scoring / calibration frame.

    Formula preprocessor (``str``): pass-through so forge() can handle it.
    Recipe: use ``bake_with_history`` when history-dependent steps exist and
    training history is available; otherwise ``bake()``, optionally dropping
    outcome columns first.

    ``preserve_new_rows`` is only honoured on the history-bake path, matching
    the previous inline ``WorkflowFit.conformal_predict`` branches.
    """
    if isinstance(pre, str):
        return data
    if not hasattr(pre, "bake"):
        raise ValueError(f"Unknown preprocessor type: {type(pre)}")

    drop_columns = [c for c in (drop_columns or []) if c]
    needs_hist = recipe_needs_history(pre) and raw_training_data is not None

    if needs_hist:
        return bake_with_history(
            pre,
            data,
            raw_training_data,
            drop_columns=drop_columns,
            preserve_new_rows=preserve_new_rows,
        )
    if drop_columns:
        bake_frame = data.drop(columns=[c for c in drop_columns if c in data.columns])
        return pre.bake(bake_frame)
    return pre.bake(data)


def attach_conformal_dates(
    conformal_preds: pd.DataFrame,
    new_data: pd.DataFrame,
    processed_data: pd.DataFrame,
) -> pd.DataFrame:
    """Reattach ``date`` from ``new_data`` when baking dropped the column.

    ``processed_data`` (the baked frame actually scored) can both lose the
    raw ``date`` column (``step_date(..., keep_original_date=False)``,
    ``step_rm(['date'])``) and have fewer rows than ``new_data`` when a
    NaN-handling step (``step_naomit``) drops rows. Row-dropping recipe
    steps preserve the original row index of the survivors, so
    correspondence is recovered here instead of assuming a naive 1:1
    positional match.

    When row correspondence cannot be established (e.g. a step reset the
    index), dates are left off rather than mis-aligned.
    """
    if "date" in conformal_preds.columns or "date" not in new_data.columns:
        return conformal_preds

    if len(conformal_preds) == len(new_data):
        conformal_preds.insert(0, "date", new_data["date"].values)
    elif (
        len(conformal_preds) == len(processed_data)
        and processed_data.index.isin(new_data.index).all()
    ):
        surviving_dates = new_data.loc[processed_data.index, "date"].values
        conformal_preds.insert(0, "date", surviving_dates)
    return conformal_preds


def aci_intervals(
    y_true,
    y_pred,
    calibration_scores,
    alpha: float = 0.1,
    gamma: float = 0.005,
    window: Optional[int] = 365,
):
    """Adaptive conformal inference (Gibbs & Candes 2021), absolute-residual scores.

    Walks the test points in time order. At step t the half-width is the
    ``ceil((n+1)(1-alpha_t))/n`` empirical quantile of the trailing ``window``
    conformity scores (calibration scores followed by already-revealed test
    scores). After y_t is revealed: ``err_t = 1[|y_t - pred_t| > q_t]`` and
    ``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)``. ``alpha_t <= 0`` gives
    an infinite interval; ``alpha_t >= 1`` a zero-width one.

    Returns (lower, upper, alpha_path) as numpy arrays.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1) for method='aci', got {alpha}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    scores = [float(s) for s in np.asarray(calibration_scores, dtype=float) if np.isfinite(s)]
    if not scores:
        raise ValueError("method='aci' needs at least one calibration residual")
    n_t = len(y_true)
    lower, upper, path = np.empty(n_t), np.empty(n_t), np.empty(n_t)
    a_t = float(alpha)
    for t in range(n_t):
        path[t] = a_t
        hist = np.asarray(scores if window is None else scores[-window:])
        if a_t <= 0:
            q = np.inf
        elif a_t >= 1:
            q = 0.0
        else:
            n = hist.size
            level = min(1.0, np.ceil((n + 1) * (1 - a_t)) / n)
            q = float(np.quantile(hist, level, method="higher"))
        lower[t], upper[t] = y_pred[t] - q, y_pred[t] + q
        if np.isfinite(y_true[t]) and np.isfinite(y_pred[t]):
            s = abs(y_true[t] - y_pred[t])
            a_t = a_t + gamma * (alpha - float(s > q))
            scores.append(s)
    return lower, upper, path


def aci_conformal_predict(
    wf_fit,
    new_data: pd.DataFrame,
    alpha=0.05,
    gamma: float = 0.005,
    calibration_data: Optional[pd.DataFrame] = None,
    window: Optional[int] = 365,
    outcome_col: Optional[str] = None,
) -> pd.DataFrame:
    """``WorkflowFit.conformal_predict(method='aci')`` implementation.

    ``new_data`` must contain the outcome and be in time order (ACI is online:
    each outcome is revealed after its interval is issued). Calibration scores
    are |residuals| on ``calibration_data`` if given, else the training residuals.
    """
    if outcome_col is None:
        outcome_col = wf_fit._conformal_outcome_column(new_data)
    if outcome_col is None:
        outcome_col = wf_fit.workflow._detect_outcome(new_data)
    if outcome_col not in new_data.columns:
        raise ValueError(f"method='aci' needs the outcome column '{outcome_col}' in new_data")

    def _score(df):
        p = wf_fit.predict(df)[".pred"].to_numpy(dtype=float)
        if len(p) != len(df):
            raise ValueError("method='aci' requires predictions row-aligned with the data")
        return df[outcome_col].to_numpy(dtype=float), p

    if calibration_data is not None:
        yc, pc = _score(calibration_data)
        cal = np.abs(yc - pc)
    else:
        out = wf_fit.extract_outputs()[0]
        tr = out[out["split"] == "train"] if "split" in out.columns else out
        cal = np.abs(tr["residuals"].to_numpy(dtype=float))
    y, p = _score(new_data)
    alphas = [alpha] if np.isscalar(alpha) else list(alpha)
    frames = []
    for a in alphas:
        lo, hi, path = aci_intervals(y, p, cal, alpha=a, gamma=gamma, window=window)
        frames.append(
            pd.DataFrame(
                {
                    ".pred": p,
                    ".pred_lower": lo,
                    ".pred_upper": hi,
                    ".conf_method": "aci",
                    ".conf_alpha": a,
                    ".aci_alpha_t": path,
                },
                index=new_data.index,
            )
        )
    res = pd.concat(frames, ignore_index=len(frames) > 1)
    if "date" in new_data.columns and len(frames) == 1:
        res.insert(0, "date", new_data["date"].values)
    return res
