"""
Partial Dependence Plot (PDP) engine.

Computes per-feature PDP curves for continuous numeric features. Each binding
produces a row in ``scores`` (with the feature's mean-abs effect as the
importance score) and a grid of rows in ``curves`` (one per grid point,
``effect`` = expected prediction at that feature value averaged over all
other features).

Strategy handling
-----------------
- ``perturb='baked'`` (default fallback): delegates to
  ``sklearn.inspection.partial_dependence`` on the baked feature matrix.
  Fast, but physically inconsistent when the binding's descendants are
  correlated (lag features in particular).
- ``perturb='raw'``: custom grid sweep that edits the raw input column,
  re-bakes through the recipe, and averages the model prediction. Required
  for time-series workflows where sklearn's independent-feature assumption
  would fabricate impossible lag/rolling combinations.

Grid
----
Every path (sklearn, statsmodels, raw) sweeps the same grid:
:func:`~py_sensitivity.engines._common.quantile_grid`, from the minimum to
the maximum of the feature, ``grid_resolution`` quantile-spaced points (or
the unique values of a discrete feature). The sklearn path receives that
grid as ``custom_values`` rather than using its own 5th-95th percentile grid.

Multi-column bindings
---------------------
A user-facing variable can resolve to several baked columns (dummies from
``step_dummy``, lag families). The baked strategy computes a separate
one-column curve for each descendant, reports the first (primary) one in
``curves``, and sets ``importance`` to the mean absolute effect over the
descendants' separate curves. It is not a joint partial dependence of the
descendants moved together; use ``perturb='raw'`` to sweep the raw input and
re-bake when a joint effect is what you want.

Deterministic features are skipped at the dispatcher level via
``exclude_deterministic``.
"""

from typing import Any, List, Optional

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_predict,
    build_feature_matrix,
    extract_estimator,
    estimator_feature_columns,
    is_statsmodels_estimator,
    model_label,
    predict_from_fit,
    quantile_grid,
    sklearn_supports_custom_grid,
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
    grid_resolution: int = 50,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    """
    Compute partial dependence curves.

    With ``perturb='baked'`` a binding with several baked columns (for
    example dummy columns) gets a separate one-column curve per column: the
    first is returned in ``curves`` and ``importance`` averages the separate
    curves. This is not a joint multi-column partial dependence; use
    ``perturb='raw'`` for that.

    Parameters
    ----------
    grid_resolution:
        Number of grid points per feature (default 50).
    sample_size:
        If set, subsample ``data`` before running PDP.
    """
    if perturb not in ("baked", "raw"):
        raise SensitivityError(f"Unknown perturb strategy: {perturb!r}")

    if sample_size is not None and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    if perturb == "baked":
        scores_df, curves_df = _run_baked(
            fit=fit,
            bridge=bridge,
            data=data,
            target=target,
            bindings=bindings,
            grid_resolution=grid_resolution,
        )
    else:
        scores_df, curves_df = _run_raw(
            fit=fit,
            bridge=bridge,
            data=data,
            target=target,
            bindings=bindings,
            grid_resolution=grid_resolution,
        )

    return SensitivityResult(
        method="pdp",
        perturb=perturb,
        scores=scores_df,
        curves=curves_df,
        metadata={
            "grid_resolution": grid_resolution,
            "sample_size": sample_size,
            "n_observations": int(len(data)),
        },
    )


# ---------------------------------------------------------------------- #
# Baked strategy: use sklearn                                            #
# ---------------------------------------------------------------------- #


def _run_baked(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    grid_resolution: int,
) -> tuple:
    estimator = extract_estimator(fit)
    X, _y, _mask = build_feature_matrix(fit, bridge, data, target)

    # sklearn's partial_dependence only accepts sklearn-compatible estimators.
    # statsmodels results objects (linear_reg/poisson_reg/glm statsmodels
    # engines) have no sklearn estimator interface, so we fall back to a manual
    # grid sweep on the baked matrix using adapted_predict (mirrors the raw-path
    # sweep, but on the already-baked estimator/matrix).
    use_sklearn_pd = (not is_statsmodels_estimator(estimator)) and sklearn_supports_custom_grid()

    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        # Each binding may map to multiple baked columns. We compute PDP on
        # each baked descendant separately and report the first (primary)
        # curve plus the mean-abs effect aggregated across descendants.
        descendants = [c for c in binding.baked_columns if c in X.columns]
        if not descendants:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        agg_abs_effect = []
        primary_curve = None

        for baked_col in descendants:
            grid_vals, centered = _pdp_curve_for_column(
                estimator,
                X,
                baked_col,
                grid_resolution,
                use_sklearn_pd,
            )
            agg_abs_effect.append(np.mean(np.abs(centered)))

            if primary_curve is None:
                primary_curve = (baked_col, grid_vals, centered)
                for gv, eff in zip(grid_vals, centered):
                    curve_rows.append(
                        {
                            "feature": binding.name,
                            "baked_feature": baked_col,
                            "observation_id": -1,
                            "feature_value": float(gv),
                            "effect": float(eff),
                        }
                    )

        importance = float(np.mean(agg_abs_effect)) if agg_abs_effect else 0.0
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": ",".join(descendants),
                "importance": importance,
                "importance_std": float("nan"),
                "n_samples_used": int(len(X)),
                "model": lbl,
                "direction": _direction_from_curve(primary_curve[2]) if primary_curve else None,
            }
        )

    scores_df = pd.DataFrame(score_rows)
    curves_df = pd.DataFrame(curve_rows) if curve_rows else None
    return scores_df, curves_df


def _pdp_curve_for_column(
    estimator: Any,
    X: pd.DataFrame,
    baked_col: str,
    grid_resolution: int,
    use_sklearn_pd: bool,
) -> tuple:
    """
    Compute a single centered PDP curve for one baked column.

    For sklearn estimators this delegates to ``sklearn.inspection``'s fast
    ``partial_dependence``. For statsmodels (and any other non-sklearn)
    estimators it performs a manual grid sweep: hold the rest of the baked
    matrix fixed, set ``baked_col`` to each grid value, average the prediction,
    then center the curve.

    Returns ``(grid_values, centered_effects)`` as numpy arrays.
    """
    if use_sklearn_pd:
        from sklearn.inspection import partial_dependence

        # sklearn rejects integer dtypes for PD/ICE grids; cast numeric ints.
        X_pd = X
        int_cols = X.select_dtypes(include=["integer"]).columns
        if len(int_cols) > 0:
            X_pd = X.copy()
            X_pd[int_cols] = X_pd[int_cols].astype(float)

        col_idx = X_pd.columns.get_loc(baked_col)
        grid = quantile_grid(X_pd[baked_col].to_numpy(dtype=float), grid_resolution)
        try:
            pdp = partial_dependence(
                estimator,
                X_pd,
                features=[col_idx],
                custom_values={col_idx: grid},
                kind="average",
            )
        except Exception as exc:
            raise SensitivityError(
                f"sklearn partial_dependence failed for {baked_col!r}: {exc}"
            ) from exc

        grid_vals = np.asarray(pdp["grid_values"][0])
        avg_vals = np.asarray(pdp["average"][0])
        return grid_vals, avg_vals - avg_vals.mean()

    # Manual sweep for statsmodels-backed estimators.
    grid = quantile_grid(X[baked_col].to_numpy(dtype=float), grid_resolution)
    if len(grid) == 0:
        return np.asarray([]), np.asarray([])

    effects = []
    for gv in grid:
        X_perturbed = X.copy()
        X_perturbed[baked_col] = gv
        try:
            preds = adapted_predict(estimator, X_perturbed)
        except Exception as exc:
            raise SensitivityError(
                f"Estimator predict failed during PDP sweep on {baked_col!r}: {exc}"
            ) from exc
        effects.append(float(np.mean(preds)))

    effects_arr = np.asarray(effects)
    return np.asarray(grid), effects_arr - effects_arr.mean()


# ---------------------------------------------------------------------- #
# Raw strategy: sweep + re-bake                                          #
# ---------------------------------------------------------------------- #


def _run_raw(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    grid_resolution: int,
) -> tuple:
    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    baseline_data = data.copy()

    for binding in bindings:
        if binding.is_deterministic:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue
        if binding.primary_column not in data.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        values = data[binding.primary_column].to_numpy(dtype=float)
        grid = quantile_grid(values, grid_resolution)
        if len(grid) == 0:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        effects = []
        for gv in grid:
            perturbed = baseline_data.copy()
            perturbed[binding.primary_column] = gv
            # predict_from_fit handles history-dependent recipes internally
            # (it detects bridge.required_history() > 0 and routes through
            # bake_with_history); no branching needed here.
            pred = predict_from_fit(fit, bridge, perturbed)
            effects.append(float(np.mean(pred)))

        effects_arr = np.asarray(effects)
        centered = effects_arr - effects_arr.mean()

        for gv, eff in zip(grid, centered):
            curve_rows.append(
                {
                    "feature": binding.name,
                    "baked_feature": binding.name,
                    "observation_id": -1,
                    "feature_value": float(gv),
                    "effect": float(eff),
                }
            )

        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": float(np.mean(np.abs(centered))),
                "importance_std": float("nan"),
                "n_samples_used": int(len(data)),
                "model": lbl,
                "direction": _direction_from_curve(centered),
            }
        )

    scores_df = pd.DataFrame(score_rows)
    curves_df = pd.DataFrame(curve_rows) if curve_rows else None
    return scores_df, curves_df


# ---------------------------------------------------------------------- #
# Helpers                                                                #
# ---------------------------------------------------------------------- #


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


def _direction_from_curve(curve: np.ndarray) -> str:
    """
    Classify a centered PDP curve as '+', '-', or 'mixed' based on whether
    the curve is monotonically increasing, decreasing, or neither.
    """
    if curve is None or len(curve) < 2:
        return "mixed"
    diffs = np.diff(curve)
    if np.all(diffs >= -1e-12):
        return "+"
    if np.all(diffs <= 1e-12):
        return "-"
    return "mixed"
