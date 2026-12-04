"""
2D Partial Dependence Plot engine.

Computes the joint partial dependence of a pair of features by sweeping
a 2D grid (Cartesian product of per-feature quantile grids) and averaging
predictions, then subtracts each feature's own 1-D partial dependence so the
surface holds the interaction only (it has zero row and column means; an
additive model gives a flat zero surface). Returns a curves DataFrame with
feature_value and feature_value_2 columns suitable for heatmap rendering,
with the number of observations nearest to each grid cell in ``n_samples``;
the share of cells with no observation is reported as ``empty_cell_share``.
"""

from typing import Any, List, Optional, Tuple

import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    build_feature_matrix,
    extract_estimator,
    mean_prediction_at,
    quantile_grid,
    rebuild_constructed,
)
from py_sensitivity.exceptions import IncompatibleMethodError, SensitivityError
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
    grid_resolution: int = 20,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    pairs: Optional[List[Tuple[str, str]]] = None,
    **_unused: Any,
) -> SensitivityResult:
    """Compute 2D partial dependence for feature pairs.

    Parameters
    ----------
    pairs:
        List of (feature1, feature2) tuples. If None, computes all
        unique pairs from bindings (can be expensive).
    grid_resolution:
        Number of grid points per feature axis. Total evaluations per
        pair = grid_resolution^2 * n_samples.
    """
    if perturb != "baked":
        raise SensitivityError("pdp_2d currently supports perturb='baked' only.")

    if bridge.is_raw_path():
        raise IncompatibleMethodError(
            f"pdp_2d needs the baked model matrix, which a raw-path time-series "
            f"engine cannot predict from (its date column is not a number). "
            f"Build the 2-D grid by hand with fit.predict() on raw copies of "
            f"the data instead."
        )

    X, y, valid_mask = build_feature_matrix(fit, bridge, data, target)
    estimator = extract_estimator(fit)

    if sample_size is not None and len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), sample_size, replace=False)
        X = X.iloc[idx].reset_index(drop=True)

    binding_map = {b.name: b for b in bindings}

    if pairs is None:
        names = [b.name for b in bindings if b.baked_columns and not b.is_deterministic]
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]

    if not pairs:
        raise SensitivityError("No feature pairs to compute 2D PDP for.")

    all_curves = []
    all_scores = []

    skipped_pairs = []
    empty_shares = {}
    for feat1, feat2 in pairs:
        b1 = binding_map.get(feat1)
        b2 = binding_map.get(feat2)
        col1 = (b1.baked_columns[0] if b1.baked_columns else feat1) if b1 else None
        col2 = (b2.baked_columns[0] if b2.baked_columns else feat2) if b2 else None

        if col1 is None or col2 is None or col1 not in X.columns or col2 not in X.columns:
            skipped_pairs.append((feat1, feat2))
            warnings.warn(
                f"2D PDP: skipping pair ({feat1!r}, {feat2!r}); "
                f"{[n for n, c in ((feat1, col1), (feat2, col2)) if c not in X.columns]} "
                f"did not resolve to a variable of this fit."
            )
            continue

        grid1 = quantile_grid(X[col1].values, grid_resolution)
        grid2 = quantile_grid(X[col2].values, grid_resolution)
        rebuild = rebuild_constructed(bridge, data, (col1, col2))

        def _at(assignment: dict) -> float:
            return mean_prediction_at(fit, bridge, data, estimator, X, assignment, rebuild)

        effects = np.empty((len(grid1), len(grid2)))
        for i, v1 in enumerate(grid1):
            for j, v2 in enumerate(grid2):
                effects[i, j] = _at({col1: v1, col2: v2})

        # Main effects: 1-D partial dependences on the same grids.
        pdp1 = np.empty(len(grid1))
        for i, v1 in enumerate(grid1):
            pdp1[i] = _at({col1: v1})
        pdp2 = np.empty(len(grid2))
        for j, v2 in enumerate(grid2):
            pdp2[j] = _at({col2: v2})

        effects_centered = (
            (effects - effects.mean())
            - (pdp1 - pdp1.mean())[:, None]
            - (pdp2 - pdp2.mean())[None, :]
        )

        counts = _cell_counts(
            X[col1].to_numpy(dtype=float), X[col2].to_numpy(dtype=float), grid1, grid2
        )
        empty_share = float(np.mean(counts == 0))
        empty_shares[f"{feat1}:{feat2}"] = empty_share

        pair_label = f"{feat1}:{feat2}"
        rows = []
        for i, v1 in enumerate(grid1):
            for j, v2 in enumerate(grid2):
                rows.append(
                    {
                        "feature": pair_label,
                        "feature_1": feat1,
                        "feature_2": feat2,
                        "baked_feature": col1,
                        "baked_feature_2": col2,
                        "feature_value": float(v1),
                        "feature_value_2": float(v2),
                        "effect": float(effects_centered[i, j]),
                        "n_samples": int(counts[i, j]),
                        "observation_id": -1,
                        "method": "pdp_2d",
                    }
                )
        all_curves.append(pd.DataFrame(rows))

        importance = float(np.mean(np.abs(effects_centered)))
        all_scores.append(
            {
                "feature": pair_label,
                "feature_1": feat1,
                "feature_2": feat2,
                "baked_feature": f"{col1},{col2}",
                "importance": importance,
                "importance_std": float(np.std(effects_centered)),
                "n_samples_used": len(X),
                "empty_cell_share": empty_share,
                "method": "pdp_2d",
            }
        )

    scores_df = pd.DataFrame(all_scores) if all_scores else pd.DataFrame()
    curves_df = pd.concat(all_curves, ignore_index=True) if all_curves else pd.DataFrame()

    return SensitivityResult(
        method="pdp_2d",
        perturb=perturb,
        scores=scores_df,
        curves=curves_df,
        metadata={
            "grid_resolution": grid_resolution,
            "sample_size": sample_size,
            "random_state": random_state,
            "n_pairs": len(all_scores),
            "skipped_pairs": skipped_pairs,
            "empty_cell_share": empty_shares,
            "n_observations": len(X),
        },
    )


def _nearest_index(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Index of the nearest grid point for each value (grid is sorted)."""
    pos = np.clip(np.searchsorted(grid, values), 1, max(len(grid) - 1, 1))
    if len(grid) == 1:
        return np.zeros(len(values), dtype=int)
    left, right = grid[pos - 1], grid[pos]
    return np.where(np.abs(values - left) <= np.abs(right - values), pos - 1, pos)


def _cell_counts(
    v1: np.ndarray, v2: np.ndarray, grid1: np.ndarray, grid2: np.ndarray
) -> np.ndarray:
    """Observations per grid cell, each observation assigned to its nearest grid point."""
    counts = np.zeros((len(grid1), len(grid2)), dtype=int)
    np.add.at(counts, (_nearest_index(v1, grid1), _nearest_index(v2, grid2)), 1)
    return counts
