"""
Friedman's H-statistic for feature interaction strength.

H² measures how much of the joint PDP variance is due to the interaction
between two features (vs. the sum of their individual PDP effects). Values
range from 0 (no interaction) to 1 (pure interaction).

Reference: Friedman & Popescu (2008), "Predictive learning via rule ensembles"
"""

from typing import Any, List, Optional, Tuple

import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_predict,
    build_feature_matrix,
    extract_estimator,
    mean_prediction_at,
    quantile_grid,
    rebuild_constructed,
)
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge


def h_statistic(
    fit: Any,
    data: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    target: Optional[str] = None,
    bridge: Optional[PreprocessBridge] = None,
    grid_resolution: int = 20,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
) -> pd.DataFrame:
    """Compute Friedman's H-statistic for feature pairs.

    Parameters
    ----------
    fit:
        Fitted model (ModelFit or WorkflowFit).
    data:
        Evaluation data containing both features and target.
    pairs:
        List of (feature1, feature2) baked column name tuples. A pair with a
        name that is not a baked column is skipped with a ``UserWarning``.
    target:
        Name of the outcome column. Inferred from the fit when omitted.
    bridge:
        PreprocessBridge (constructed automatically if None).
    grid_resolution:
        Number of grid points per feature for PDP estimation.
    sample_size:
        Subsample data if set (speeds up computation).
    random_state:
        Seed for subsampling.

    Returns
    -------
    DataFrame with columns: feature_1, feature_2, h_squared, h_stat,
    interaction_variance, n_samples (rows that entered the partial
    dependences, after dropped rows and ``sample_size``). ``interaction_variance`` is the unnormalised
    ``Var(PDP_12 - PDP_1 - PDP_2)`` in squared outcome units; H² is a ratio,
    so a pair with a tiny joint variance can show a sizeable H² on noise.
    Read the two together.
    """
    if bridge is None:
        bridge = PreprocessBridge(fit)
    if target is None:
        from py_sensitivity.core import _infer_target

        target = _infer_target(fit, data)
        if target is None:
            raise SensitivityError("Could not infer target column. Pass target='...' explicitly.")

    X, y, valid_mask = build_feature_matrix(fit, bridge, data, target)
    estimator = extract_estimator(fit)

    if sample_size is not None and len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), sample_size, replace=False)
        X = X.iloc[idx].reset_index(drop=True)

    results = []
    for feat1, feat2 in pairs:
        if feat1 not in X.columns or feat2 not in X.columns:
            missing = [f for f in (feat1, feat2) if f not in X.columns]
            warnings.warn(
                f"h_statistic: skipping pair ({feat1!r}, {feat2!r}); {missing} "
                f"is not a baked column of this fit."
            )
            continue

        h2, var_int = _h_squared_pair(
            X,
            estimator,
            feat1,
            feat2,
            grid_resolution,
            fit=fit,
            bridge=bridge,
            data=data,
        )
        results.append(
            {
                "feature_1": feat1,
                "feature_2": feat2,
                "h_squared": h2,
                "h_stat": np.sqrt(max(h2, 0.0)),
                "interaction_variance": var_int,
                "n_samples": int(len(X)),
            }
        )

    return (
        pd.DataFrame(results)
        if results
        else pd.DataFrame(
            columns=[
                "feature_1",
                "feature_2",
                "h_squared",
                "h_stat",
                "interaction_variance",
                "n_samples",
            ]
        )
    )


def _h_squared_pair(
    X: pd.DataFrame,
    estimator: Any,
    col1: str,
    col2: str,
    grid_resolution: int,
    fit: Any = None,
    bridge: Optional[PreprocessBridge] = None,
    data: Optional[pd.DataFrame] = None,
) -> Tuple[float, float]:
    """Compute H² and the unnormalised interaction variance for one pair.

    H² = Var(PDP_12 - PDP_1 - PDP_2) / Var(PDP_12)

    where PDP_12 is the joint 2D partial dependence, PDP_1 and PDP_2 are
    the marginal 1D partial dependences.
    """
    grid1 = quantile_grid(X[col1].values, grid_resolution)
    grid2 = quantile_grid(X[col2].values, grid_resolution)
    rebuild = (
        bridge is not None and data is not None and rebuild_constructed(bridge, data, (col1, col2))
    )

    def _at(assignment: dict) -> float:
        if fit is None or bridge is None or data is None:
            frame = X.copy()
            for name, value in assignment.items():
                frame[name] = value
            return float(np.mean(adapted_predict(estimator, frame)))
        return mean_prediction_at(fit, bridge, data, estimator, X, assignment, rebuild)

    pdp_1 = _marginal_pdp(col1, grid1, _at)
    pdp_2 = _marginal_pdp(col2, grid2, _at)

    n1, n2 = len(grid1), len(grid2)
    pdp_12 = np.empty((n1, n2))

    for i, v1 in enumerate(grid1):
        for j, v2 in enumerate(grid2):
            pdp_12[i, j] = _at({col1: v1, col2: v2})

    pdp_12_centered = pdp_12 - pdp_12.mean()

    interaction = np.empty((n1, n2))
    for i in range(n1):
        for j in range(n2):
            interaction[i, j] = pdp_12_centered[i, j] - pdp_1[i] - pdp_2[j]

    var_joint = np.var(pdp_12_centered)
    var_interaction = np.var(interaction)

    if var_joint < 1e-12:
        return 0.0, float(var_interaction)

    return float(np.clip(var_interaction / var_joint, 0.0, 1.0)), float(var_interaction)


def _marginal_pdp(col: str, grid: np.ndarray, mean_at) -> np.ndarray:
    """Compute centered 1D PDP values for a feature."""
    pdp = np.empty(len(grid))
    for i, val in enumerate(grid):
        pdp[i] = mean_at({col: val})
    return pdp - pdp.mean()
