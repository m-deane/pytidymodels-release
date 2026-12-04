"""Structured, machine-readable summary of a SHAP result.

``shap_fact_sheet`` condenses the long-format frame produced by ``explain()``
(one row per observation x feature) into the handful of facts a reader, a report
or an agent needs: ranked mean |SHAP|, each feature's share of the total, the
direction of its effect and an additivity check. Every statement a narrator makes
about the SHAP result should be traceable to a field here.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

_REQUIRED = ("observation_id", "variable", "shap_value")
_DIRECTION_CORR = 0.3


def _direction(values: pd.Series, shap: pd.Series) -> str:
    """Spearman sign of (feature value, SHAP value): positive/negative/mixed/n/a."""
    v = pd.to_numeric(values, errors="coerce")
    if v.notna().sum() < 3 or v.nunique() < 2 or shap.nunique() < 2:
        return "n/a"
    rho = v.corr(shap, method="spearman")
    if rho is None or np.isnan(rho):
        return "n/a"
    if rho >= _DIRECTION_CORR:
        return "positive"
    if rho <= -_DIRECTION_CORR:
        return "negative"
    return "mixed"


def shap_fact_sheet(shap_df: pd.DataFrame, top_n: int = 10) -> Dict[str, Any]:
    """Summarise a long-format SHAP frame.

    Args:
        shap_df: Frame with ``observation_id``, ``variable``, ``shap_value`` and,
            optionally, ``feature_value``, ``base_value`` and ``prediction``.
        top_n: Number of top features to include.

    Returns:
        ``{"n_observations", "n_features", "base_value", "features": [...],
        "additivity": {...}}``. Each feature has ``rank``, ``feature``,
        ``mean_abs_shap``, ``share_of_total`` (fraction of summed mean |SHAP| over
        *all* features) and ``direction`` (``positive`` = higher feature values
        raise the prediction, ``negative`` = lower it, ``mixed`` = no monotone
        pattern, ``n/a`` = not computable). ``additivity`` reports the largest
        |base + sum(SHAP) - prediction|; ``status`` is ``unchecked`` without the
        needed columns.

    Raises:
        ValueError: if a required column is missing or ``top_n < 1``.
    """
    missing = [c for c in _REQUIRED if c not in shap_df.columns]
    if missing:
        raise ValueError(f"SHAP frame is missing columns {missing}; got {list(shap_df.columns)}")
    if top_n < 1:
        raise ValueError("top_n must be >= 1")

    grouped = shap_df.groupby("variable")["shap_value"]
    mean_abs = grouped.apply(lambda s: float(np.abs(s).mean())).sort_values(ascending=False)
    total = float(mean_abs.sum())

    features = []
    for rank, (name, value) in enumerate(mean_abs.head(top_n).items(), start=1):
        sub = shap_df[shap_df["variable"] == name]
        direction = (
            _direction(sub["feature_value"], sub["shap_value"])
            if "feature_value" in sub.columns
            else "n/a"
        )
        features.append(
            {
                "rank": rank,
                "feature": str(name),
                "mean_abs_shap": float(value),
                "share_of_total": float(value / total) if total > 0 else 0.0,
                "direction": direction,
            }
        )

    base_value = float(shap_df["base_value"].iloc[0]) if "base_value" in shap_df.columns else None
    additivity: Dict[str, Any] = {"status": "unchecked", "max_abs_error": None}
    if base_value is not None and "prediction" in shap_df.columns:
        per_obs = shap_df.groupby("observation_id").agg(
            total=("shap_value", "sum"), prediction=("prediction", "first")
        )
        err = float(np.abs(base_value + per_obs["total"] - per_obs["prediction"]).max())
        scale = max(1.0, float(per_obs["prediction"].abs().max()))
        additivity = {"status": "ok" if err <= 1e-3 * scale else "violated", "max_abs_error": err}

    return {
        "n_observations": int(shap_df["observation_id"].nunique()),
        "n_features": int(mean_abs.shape[0]),
        "base_value": base_value,
        "features": features,
        "additivity": additivity,
    }
