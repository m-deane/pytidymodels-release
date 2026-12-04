"""
Accumulated Local Effects (ALE) engine.

Migrated from ``py_story/analysis/ale_curves.py``. ALE partitions the feature
range into quantile bins and, within each bin, computes the average change
in prediction when the feature crosses the bin boundary (holding all other
features at their observed values within that bin). The per-bin local
effects are then accumulated to form the ALE curve, which is centered so
its mean is zero.

Why ALE matters for py-tidymodels
---------------------------------
ALE is the most defensible global-effect method when features are
correlated — which is almost always the case for workflows with
step_lag / step_rolling / step_ewm features. Unlike PDP, ALE never forces
the model to see physically impossible feature combinations.

Strategy handling
-----------------
- ``perturb='baked'`` (default): operates on the baked feature matrix
  directly. The vendored implementation perturbs a single baked column by
  assigning it to the bin edges; other baked columns are held at their
  observed values within the bin. For independent features this is
  identical to PDP; for correlated features it is the unbiased estimate.
- ``perturb='raw'``: perturbs the raw input column (and re-bakes through
  the recipe) instead of the baked column. Use this when you want ALE for
  the raw-input interpretation ("ALE of sales" instead of
  "ALE of sales_lag_7").
"""

from typing import Any, List, Optional
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_predict,
    bin_edges_from_quantiles,
    build_feature_matrix,
    extract_estimator,
    model_label,
    predict_from_fit,
)
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult


def run(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "baked",
    n_bins: int = 20,
    min_samples_per_bin: Optional[int] = None,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    if perturb not in ("baked", "raw"):
        raise SensitivityError(f"Unknown perturb strategy: {perturb!r}")

    if sample_size is not None and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    if perturb == "baked":
        scores_df, curves_df = _run_baked(
            fit, bridge, data, target, bindings, n_bins, min_samples_per_bin
        )
    else:
        scores_df, curves_df = _run_raw(
            fit, bridge, data, target, bindings, n_bins, min_samples_per_bin
        )

    return SensitivityResult(
        method="ale",
        perturb=perturb,
        scores=scores_df,
        curves=curves_df,
        metadata={
            "n_bins": n_bins,
            "min_samples_per_bin": min_samples_per_bin,
            "sample_size": sample_size,
            "n_observations": int(len(data)),
        },
    )


# ---------------------------------------------------------------------- #
# Baked strategy                                                         #
# ---------------------------------------------------------------------- #


def _run_baked(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    n_bins: int,
    min_samples_per_bin: Optional[int],
) -> tuple:
    """ALE on baked feature columns."""
    estimator = extract_estimator(fit)
    X, _y, valid_mask = build_feature_matrix(fit, bridge, data, target)

    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        descendants = [c for c in binding.baked_columns if c in X.columns]
        if not descendants:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        baked_col = descendants[0]
        feature_values = X[baked_col].to_numpy(dtype=float)

        curve_df = _compute_ale_curve_baked(
            estimator=estimator,
            X=X,
            feature_col=baked_col,
            feature_values=feature_values,
            n_bins=n_bins,
            min_samples_per_bin=min_samples_per_bin,
        )

        if curve_df.empty:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        for _, row in curve_df.iterrows():
            curve_rows.append(
                {
                    "feature": binding.name,
                    "baked_feature": baked_col,
                    "observation_id": -1,
                    "feature_value": float(row["feature_value"]),
                    "effect": float(row["ale"]),
                    "n_samples": int(row["n_samples"]),
                }
            )

        ale_vals = curve_df["ale"].values
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": baked_col,
                "importance": float(np.mean(np.abs(ale_vals))),
                "importance_std": float("nan"),
                "n_samples_used": int(curve_df["n_samples"].sum()),
                "model": lbl,
                "direction": _direction_from_ale(ale_vals),
            }
        )

    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(curve_rows) if curve_rows else None,
    )


def _compute_ale_curve_baked(
    estimator: Any,
    X: pd.DataFrame,
    feature_col: str,
    feature_values: np.ndarray,
    n_bins: int,
    min_samples_per_bin: Optional[int],
) -> pd.DataFrame:
    """
    Core ALE computation for a single baked column.

    Uses the sklearn estimator's ``predict`` method directly on the baked
    feature matrix (no re-baking). This is the baked-strategy path.
    """
    n_samples = len(feature_values)

    if min_samples_per_bin is None:
        min_samples_per_bin = max(1, n_samples // (n_bins * 2))

    bin_edges = bin_edges_from_quantiles(feature_values, n_bins)
    if len(bin_edges) < 3:
        warnings.warn(
            f"Not enough unique values in {feature_col!r} for ALE. Returning empty curve."
        )
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    # np.digitize returns indices 0..len(edges). Values at/above the last edge
    # get index len(edges), which the loop below never visits. Clip to the
    # real-bin range so max-valued rows are not silently dropped.
    bin_indices = np.clip(np.digitize(feature_values, bin_edges), 1, len(bin_edges) - 1)

    local_effects = []
    bin_centers = []
    bin_counts = []

    for i in range(1, len(bin_edges)):
        in_bin = bin_indices == i
        if in_bin.sum() < min_samples_per_bin:
            continue

        bin_X_lower = X[in_bin].copy()
        bin_X_upper = bin_X_lower.copy()
        bin_X_lower[feature_col] = bin_edges[i - 1]
        bin_X_upper[feature_col] = bin_edges[i]

        try:
            # adapted_predict handles both sklearn and statsmodels estimators
            # (the latter need an aligned const column for predict).
            pred_lower = adapted_predict(estimator, bin_X_lower)
            pred_upper = adapted_predict(estimator, bin_X_upper)
        except Exception as exc:
            raise SensitivityError(
                f"Estimator predict failed during ALE on {feature_col!r}: {exc}"
            ) from exc

        local_effects.append(float(np.mean(pred_upper - pred_lower)))
        bin_centers.append((bin_edges[i - 1] + bin_edges[i]) / 2)
        bin_counts.append(int(in_bin.sum()))

    if not local_effects:
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    ale_values = _centre_values(local_effects, bin_counts)

    return pd.DataFrame(
        {
            "feature_value": bin_centers,
            "ale": ale_values,
            "n_samples": bin_counts,
        }
    )


# ---------------------------------------------------------------------- #
# Raw strategy                                                           #
# ---------------------------------------------------------------------- #


def _run_raw(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    n_bins: int,
    min_samples_per_bin: Optional[int],
) -> tuple:
    """
    ALE on raw input columns. Perturbs the raw column, re-bakes via the
    workflow, and calls fit.predict(). Slower but coherent for workflows
    with lag/rolling features.
    """
    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        if binding.is_deterministic or binding.primary_column not in data.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        values = data[binding.primary_column].to_numpy(dtype=float)
        curve_df = _compute_ale_curve_raw(
            fit=fit,
            bridge=bridge,
            data=data,
            primary_column=binding.primary_column,
            feature_values=values,
            n_bins=n_bins,
            min_samples_per_bin=min_samples_per_bin,
        )

        if curve_df.empty:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        for _, row in curve_df.iterrows():
            curve_rows.append(
                {
                    "feature": binding.name,
                    "baked_feature": binding.name,
                    "observation_id": -1,
                    "feature_value": float(row["feature_value"]),
                    "effect": float(row["ale"]),
                    "n_samples": int(row["n_samples"]),
                }
            )

        ale_vals = curve_df["ale"].values
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": float(np.mean(np.abs(ale_vals))),
                "importance_std": float("nan"),
                "n_samples_used": int(curve_df["n_samples"].sum()),
                "model": lbl,
                "direction": _direction_from_ale(ale_vals),
            }
        )

    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(curve_rows) if curve_rows else None,
    )


def _compute_ale_curve_raw(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    primary_column: str,
    feature_values: np.ndarray,
    n_bins: int,
    min_samples_per_bin: Optional[int],
) -> pd.DataFrame:
    n_samples = len(feature_values)

    if min_samples_per_bin is None:
        min_samples_per_bin = max(1, n_samples // (n_bins * 2))

    bin_edges = bin_edges_from_quantiles(feature_values, n_bins)
    if len(bin_edges) < 3:
        warnings.warn(
            f"Not enough unique values in {primary_column!r} for ALE. Returning empty curve."
        )
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    bin_indices = np.clip(np.digitize(feature_values, bin_edges), 1, len(bin_edges) - 1)

    local_effects = []
    bin_centers = []
    bin_counts = []

    for i in range(1, len(bin_edges)):
        in_bin = bin_indices == i
        if in_bin.sum() < min_samples_per_bin:
            continue

        bin_data = data[in_bin]
        bin_data_lower = bin_data.copy()
        bin_data_upper = bin_data.copy()
        bin_data_lower[primary_column] = bin_edges[i - 1]
        bin_data_upper[primary_column] = bin_edges[i]

        pred_lower = predict_from_fit(fit, bridge, bin_data_lower)
        pred_upper = predict_from_fit(fit, bridge, bin_data_upper)

        local_effects.append(float(np.mean(pred_upper - pred_lower)))
        bin_centers.append((bin_edges[i - 1] + bin_edges[i]) / 2)
        bin_counts.append(int(in_bin.sum()))

    if not local_effects:
        return pd.DataFrame({"feature_value": [], "ale": [], "n_samples": []})

    ale_values = _centre_values(local_effects, bin_counts)

    return pd.DataFrame(
        {
            "feature_value": bin_centers,
            "ale": ale_values,
            "n_samples": bin_counts,
        }
    )


# ---------------------------------------------------------------------- #
# Helpers                                                                #
# ---------------------------------------------------------------------- #


def _centre_values(local_effects: List[float], bin_counts: List[int]) -> np.ndarray:
    """
    ALE value at each bin centre, following the ALEPlot convention.

    The accumulated effect is known at the bin edges (0 at the lowest edge,
    then the running sum of the local effects). The value at a bin's centre
    is the mean of its two edge values. The curve is then centred with the
    bin-count weights so that E_X[ALE(X)] = 0 (Apley & Zhu 2020); an
    unweighted mean would bias the centre when bin counts are uneven.
    """
    upper = np.cumsum(local_effects)
    lower = np.concatenate([[0.0], upper[:-1]])
    centre = (lower + upper) / 2.0
    counts = np.asarray(bin_counts, dtype=float)
    return centre - np.average(centre, weights=counts)


def _empty_score_row(name: str, lbl: str) -> dict:
    return {
        "feature": name,
        "baked_feature": name,
        "importance": 0.0,
        "importance_std": float("nan"),
        "n_samples_used": 0,
        "model": lbl,
        "direction": None,
    }


def _direction_from_ale(ale_values: np.ndarray) -> str:
    """
    Classify an ALE curve as ``'+'``, ``'-'``, or ``'mixed'`` based on the
    accumulated local effects trend. Uses the same convention as the PDP
    engine's ``_direction_from_curve``.
    """
    if ale_values is None or len(ale_values) < 2:
        return "mixed"
    diffs = np.diff(ale_values)
    if np.all(diffs >= -1e-12):
        return "+"
    if np.all(diffs <= 1e-12):
        return "-"
    return "mixed"
