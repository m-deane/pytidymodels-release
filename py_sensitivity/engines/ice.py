"""
Individual Conditional Expectation (ICE) engine.

ICE disaggregates a PDP curve into per-observation curves, revealing
heterogeneous effects that PDP averages away. One baseline row per
observation is swept across the feature grid, and each row's prediction
trajectory becomes one curve in the result's ``curves`` frame.

For efficiency, ICE defaults to the ``'baked'`` strategy via sklearn's
``partial_dependence(kind='individual')``. The ``'raw'`` strategy is
implemented manually for recipe workflows that need coherent lag features.
"""

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_predict,
    build_feature_matrix,
    extract_estimator,
    is_statsmodels_estimator,
    model_label,
    predict_from_fit,
    quantile_grid,
    sklearn_supports_custom_grid,
)
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult

# Default cap on the number of observations traced. ICE curves can be huge
# on large datasets; callers can override with ``sample_size``.
DEFAULT_ICE_SAMPLE_SIZE = 50


def run(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "baked",
    grid_resolution: int = 30,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    if perturb not in ("baked", "raw"):
        raise SensitivityError(f"Unknown perturb strategy: {perturb!r}")

    if sample_size is None:
        sample_size = DEFAULT_ICE_SAMPLE_SIZE

    # Curves are traced for a subsample of rows, but the grid is built from
    # every row and each curve keeps its row's original id.
    if perturb == "baked":
        scores_df, curves_df, n_total, n_traced = _run_baked(
            fit, bridge, data, target, bindings, grid_resolution, sample_size, random_state
        )
    else:
        scores_df, curves_df, n_total, n_traced = _run_raw(
            fit, bridge, data, target, bindings, grid_resolution, sample_size, random_state
        )

    return SensitivityResult(
        method="ice",
        perturb=perturb,
        scores=scores_df,
        curves=curves_df,
        metadata={
            "grid_resolution": grid_resolution,
            "sample_size": sample_size,
            "n_observations": int(n_traced),
            "n_observations_total": int(n_total),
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
    grid_resolution: int,
    sample_size: int,
    random_state: Optional[int],
) -> tuple:
    estimator = extract_estimator(fit)
    X, _y, _mask = build_feature_matrix(fit, bridge, data, target)
    n_total = len(X)
    row_ids = _choose_rows(n_total, sample_size, random_state)

    # sklearn's partial_dependence only accepts sklearn-compatible estimators.
    # statsmodels results objects have no sklearn interface, so we fall back to
    # a manual per-observation grid sweep on the baked matrix using
    # adapted_predict (mirrors the raw-path ICE sweep on the baked estimator).
    use_sklearn_pd = (not is_statsmodels_estimator(estimator)) and sklearn_supports_custom_grid()

    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    # If baking dropped every row (e.g. lag/rolling steps NaN-out the whole
    # evaluation frame), there is no observation to trace. Degrade gracefully
    # with an empty score row per binding rather than letting an empty matrix
    # reach sklearn's partial_dependence / StandardScaler (which raises a raw
    # "Found array with 0 sample(s)" ValueError) or the statsmodels sweep.
    if len(X) == 0:
        for binding in bindings:
            score_rows.append(_empty_score_row(binding.name, lbl))
        return pd.DataFrame(score_rows), None, n_total, 0

    for binding in bindings:
        descendants = [c for c in binding.baked_columns if c in X.columns]
        if not descendants:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        # For ICE, report on the primary descendant only (otherwise curves
        # get unwieldy quickly).
        baked_col = descendants[0]

        grid_vals, individual = _ice_curves_for_column(
            estimator, X, baked_col, grid_resolution, use_sklearn_pd, row_ids
        )
        if individual.size == 0:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        # Center each row so curves are comparable
        centered = individual - individual.mean(axis=1, keepdims=True)

        for pos in range(centered.shape[0]):
            for gv, eff in zip(grid_vals, centered[pos]):
                curve_rows.append(
                    {
                        "feature": binding.name,
                        "baked_feature": baked_col,
                        "observation_id": int(row_ids[pos]),
                        "feature_value": float(gv),
                        "effect": float(eff),
                    }
                )

        avg_curve = centered.mean(axis=0)
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": baked_col,
                "importance": float(np.mean(np.abs(avg_curve))),
                # Heterogeneity of the individual curves: the mean (over grid
                # points) of the cross-observation std at each grid point.
                # Using std of per-row means here is always ~0 because each
                # row was just centered to mean zero (axis=1), so it measured
                # nothing. Std across observations (axis=0) is the spread that
                # distinguishes ICE from a plain PDP.
                "importance_std": float(np.mean(np.std(centered, axis=0))),
                "n_samples_used": int(centered.shape[0]),
                "model": lbl,
            }
        )

    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(curve_rows) if curve_rows else None,
        n_total,
        len(row_ids),
    )


def _choose_rows(n_rows: int, sample_size: int, random_state: Optional[int]) -> np.ndarray:
    """Sorted positions of the rows to trace (all rows when few enough)."""
    if n_rows <= sample_size:
        return np.arange(n_rows)
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n_rows, size=sample_size, replace=False))


def _ice_curves_for_column(
    estimator: Any,
    X: pd.DataFrame,
    baked_col: str,
    grid_resolution: int,
    use_sklearn_pd: bool,
    row_ids: np.ndarray,
) -> tuple:
    """
    Compute per-observation ICE trajectories for one baked column.

    For sklearn estimators this delegates to ``sklearn.inspection``'s
    ``partial_dependence(kind='individual')``. For statsmodels (and any other
    non-sklearn) estimators it performs a manual grid sweep: for each grid
    value, set ``baked_col`` to that value across all rows and predict, building
    an ``(n_obs, n_grid)`` matrix of individual trajectories.

    The grid is the shared quantile grid of ``baked_col`` over every row of
    ``X``; only the rows in ``row_ids`` are traced.

    Returns ``(grid_values, individual)`` where ``individual`` is the
    ``(len(row_ids), n_grid)`` matrix of (uncentered) predictions.
    """
    grid = quantile_grid(X[baked_col].to_numpy(dtype=float), grid_resolution)
    if len(grid) == 0:
        return np.asarray([]), np.asarray([])
    X = X.iloc[row_ids].reset_index(drop=True)
    if use_sklearn_pd:
        from sklearn.inspection import partial_dependence

        # sklearn rejects integer dtypes for PD/ICE grids; cast numeric ints.
        X_pd = X
        int_cols = X.select_dtypes(include=["integer"]).columns
        if len(int_cols) > 0:
            X_pd = X.copy()
            X_pd[int_cols] = X_pd[int_cols].astype(float)

        col_idx = X_pd.columns.get_loc(baked_col)
        try:
            ice_result = partial_dependence(
                estimator,
                X_pd,
                features=[col_idx],
                custom_values={col_idx: grid},
                kind="individual",
            )
        except Exception as exc:
            raise SensitivityError(
                f"sklearn partial_dependence (ICE) failed for {baked_col!r}: {exc}"
            ) from exc

        grid_vals = np.asarray(ice_result["grid_values"][0])
        individual = np.asarray(ice_result["individual"][0])
        return grid_vals, individual

    # Manual per-observation sweep for statsmodels-backed estimators.
    # (n_grid, n_obs) then transpose to (n_obs, n_grid)
    pred_matrix = np.zeros((len(grid), len(X)))
    for gi, gv in enumerate(grid):
        X_perturbed = X.copy()
        X_perturbed[baked_col] = gv
        try:
            pred_matrix[gi] = adapted_predict(estimator, X_perturbed)
        except Exception as exc:
            raise SensitivityError(
                f"Estimator predict failed during ICE sweep on {baked_col!r}: {exc}"
            ) from exc

    return np.asarray(grid), pred_matrix.T


# ---------------------------------------------------------------------- #
# Raw strategy                                                           #
# ---------------------------------------------------------------------- #


def _run_raw(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    grid_resolution: int,
    sample_size: int,
    random_state: Optional[int],
) -> tuple:
    curve_rows = []
    score_rows = []
    lbl = model_label(fit)
    n_total = len(data)
    row_ids = _choose_rows(n_total, sample_size, random_state)
    traced = data.iloc[row_ids].reset_index(drop=True)

    for binding in bindings:
        if binding.is_deterministic or binding.primary_column not in data.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        values = data[binding.primary_column].to_numpy(dtype=float)
        grid = quantile_grid(values, grid_resolution)
        if len(grid) == 0:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        # (n_grid, n_obs) matrix of predictions
        pred_matrix = np.zeros((len(grid), len(traced)))
        for gi, gv in enumerate(grid):
            perturbed = traced.copy()
            perturbed[binding.primary_column] = gv
            preds = predict_from_fit(fit, bridge, perturbed)
            pred_matrix[gi] = preds

        # Each observation's curve, centered
        individual = pred_matrix.T  # (n_obs, n_grid)
        centered = individual - individual.mean(axis=1, keepdims=True)

        for pos in range(centered.shape[0]):
            for gv, eff in zip(grid, centered[pos]):
                curve_rows.append(
                    {
                        "feature": binding.name,
                        "baked_feature": binding.name,
                        "observation_id": int(row_ids[pos]),
                        "feature_value": float(gv),
                        "effect": float(eff),
                    }
                )

        avg_curve = centered.mean(axis=0)
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": float(np.mean(np.abs(avg_curve))),
                # See _run_baked: cross-observation spread (axis=0), not std of
                # per-row means (which is ~0 after axis=1 centering).
                "importance_std": float(np.mean(np.std(centered, axis=0))),
                "n_samples_used": int(centered.shape[0]),
                "model": lbl,
            }
        )

    return (
        pd.DataFrame(score_rows),
        pd.DataFrame(curve_rows) if curve_rows else None,
        n_total,
        len(row_ids),
    )


def _empty_score_row(name: str, lbl: str) -> dict:
    return {
        "feature": name,
        "baked_feature": name,
        "importance": 0.0,
        "importance_std": float("nan"),
        "n_samples_used": 0,
        "model": lbl,
    }
