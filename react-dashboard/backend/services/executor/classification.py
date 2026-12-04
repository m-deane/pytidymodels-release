"""Held-out prediction helpers for classification fits on the standard path.

Classification-only engines (C5_rules, discrim_linear, discrim_quad,
naive_bayes, logistic_reg) reject the default ``type="numeric"``; they predict
``type="class"`` (labels) and ``type="prob"`` (one column per class).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def is_classification_fit(wf_fit: Any) -> bool:
    """True when the fitted workflow's model spec is in classification mode."""
    try:
        return getattr(wf_fit.workflow.spec, "mode", None) == "classification"
    except AttributeError:
        return False


def predict_test(wf_fit: Any, test_data: pd.DataFrame) -> pd.DataFrame:
    """Test-set predictions in the shape the executor consumes.

    Regression fits keep the default ``predict(test_data)``. Classification fits
    predict ``type="class"`` and expose the labels as ``.pred`` (so row-building
    code is shared); ``type="prob"`` columns (``.pred_<class>``) are appended
    when the engine supports them.
    """
    if not is_classification_fit(wf_fit):
        return wf_fit.predict(test_data)
    labels = wf_fit.predict(test_data, type="class")
    out = labels.rename(columns={".pred_class": ".pred"})
    try:
        probs = wf_fit.predict(test_data, type="prob")
    except Exception as exc:  # engine without probabilities: labels still valid
        logger.debug(f"No class probabilities for test predictions: {exc}")
        return out
    prob_cols = [c for c in probs.columns if c.startswith(".pred_") and c != ".pred_class"]
    if len(probs) == len(out):
        out = pd.concat([out, probs[prob_cols].set_axis(out.index)], axis=1)
    return out


def prob_columns(test_preds: pd.DataFrame) -> List[str]:
    return [c for c in test_preds.columns if c.startswith(".pred_")]


def add_classification_test_columns(
    test_out: pd.DataFrame, test_preds: Optional[pd.DataFrame]
) -> None:
    """Replace numeric residuals with a 0/1 miss flag and attach probabilities.

    Probabilities are attached only when ``test_preds`` has exactly one row per
    ``test_out`` row; a frame of another length (the evaluate() alignment
    fallback) cannot be matched row for row, so its probabilities are dropped.
    """
    test_out["residuals"] = (
        test_out["actuals"].astype(str).values != test_out["fitted"].astype(str).values
    ).astype(float)
    if test_preds is None or len(test_preds) != len(test_out):
        return
    for col in prob_columns(test_preds):
        test_out["prob_" + col[len(".pred_") :]] = test_preds[col].to_numpy()


def accuracy_rows(y_true: Any, y_pred: Any, wf_id: str) -> List[Dict[str, Any]]:
    """Long-format ``split="test"`` accuracy row (the stats contract)."""
    t = pd.Series(np.asarray(y_true)).astype(str).to_numpy()
    p = pd.Series(np.asarray(y_pred)).astype(str).to_numpy()
    if len(t) == 0 or len(t) != len(p):
        return []
    return [
        {
            "metric": "accuracy",
            "value": float((t == p).mean()),
            "split": "test",
            "wflow_id": wf_id,
            "model_id": wf_id,
        }
    ]
