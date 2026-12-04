"""
Scenario-based sensitivity engines: OAT, tornado, elasticity.

These three methods answer business-facing questions about how the forecast
responds to deliberate shocks to individual inputs. They all share the same
underlying operation — perturb one raw input, predict, compare to a baseline
— but differ in how the shock is specified and how the result is summarized:

- **OAT (One-at-a-Time)**: sweep each feature across a user-specified set of
  shock magnitudes (e.g. ``[-0.2, -0.1, 0, 0.1, 0.2]``) expressed as
  fractional changes relative to the baseline value. Produces a curve per
  feature (``curves`` frame) plus a scalar importance (mean-abs effect).

- **Tornado**: symmetric ±shock_pct perturbation per feature. Produces one
  pair of predictions per feature (low, high). Importance is the gap
  between low and high forecasts. Classic stakeholder chart.

- **Elasticity**: computes ``(pct_change_output) / (pct_change_input)`` at
  ±shock_pct. Unit-free, directly comparable across features with
  different scales.

All three methods are natively Strategy A (raw perturbation, re-bake through
the recipe) because their semantics are defined over user-controllable raw
inputs, not baked feature columns. The core dispatcher's silent-fallback
rule still applies: non-TS workflows with no history-dependent steps get
Strategy B under the hood (functionally identical, faster).
"""

from typing import Any, List, Optional, Sequence
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    model_label,
    predict_from_fit,
)
from py_sensitivity.exceptions import SensitivityError
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult

# Columns whose mean magnitude falls below this threshold get an
# additive-shock fallback, because `value * (1 + shock)` collapses to ~0
# on zero-valued/zero-centered columns (indicators, dummies, centered
# features) and silently makes them look trivially unimportant.
_MULTIPLICATIVE_SHOCK_ABS_THRESHOLD = 1e-8


SHOCK_TYPES = ("proportional", "additive", "sd")


def _check_shock_type(shock_type: str) -> str:
    if shock_type not in SHOCK_TYPES:
        raise SensitivityError(
            f"Invalid shock_type={shock_type!r}. Use one of {list(SHOCK_TYPES)}."
        )
    return shock_type


def _resolve_baseline(
    data_eval: pd.DataFrame,
    baseline: Optional[pd.DataFrame],
    sample_size: Optional[int],
    random_state: Optional[int],
    method: str,
) -> pd.DataFrame:
    """
    The rows that get shocked. ``baseline=`` is deprecated: when given, its
    rows are the shocked rows and the reference (so the bars carry no
    offset between a reference mean and a different set of shocked rows).
    """
    if baseline is None:
        return data_eval
    warnings.warn(
        f"{method}: baseline= is deprecated and will be removed; pass the "
        f"baseline rows as `data` instead. Until then the baseline rows "
        f"themselves are shocked and used as the reference.",
        DeprecationWarning,
        stacklevel=4,
    )
    return _subsample(baseline, sample_size, random_state)


def _apply_shock(series: pd.Series, shock: float, shock_type: str = "proportional") -> pd.Series:
    """
    Apply a shock to a feature column.

    ``'proportional'`` scales by ``(1 + shock)``, falling back to an additive
    std-scaled shock for near-zero baselines. ``'additive'`` adds ``shock``
    in the column's own units. ``'sd'`` adds ``shock`` standard deviations.
    """
    if shock_type == "additive":
        return series + shock
    if shock_type == "sd":
        sd = float(np.nanstd(series.to_numpy(dtype=float))) if len(series) else 0.0
        if not np.isfinite(sd) or sd < _MULTIPLICATIVE_SHOCK_ABS_THRESHOLD:
            sd = 1.0
        return series + shock * sd
    values = series.to_numpy(dtype=float)
    abs_mean = float(np.nanmean(np.abs(values))) if len(values) else 0.0
    if abs_mean >= _MULTIPLICATIVE_SHOCK_ABS_THRESHOLD:
        return series * (1.0 + shock)
    scale = float(np.nanstd(values)) if len(values) else 0.0
    if not np.isfinite(scale) or scale < _MULTIPLICATIVE_SHOCK_ABS_THRESHOLD:
        scale = 1.0
    return series + shock * scale


def _shock_strategy(perturb: str, bridge: PreprocessBridge, method: str) -> str:
    """
    The strategy a shock engine actually uses. OAT, tornado and elasticity
    always shock the raw primary column and re-bake it. On a formula fit
    that equals a baked shock; on a recipe fit it does not, so a
    ``perturb='baked'`` request runs raw, warns and is reported as ``'raw'``.
    """
    if perturb == "baked" and bridge.has_recipe:
        warnings.warn(
            f"{method}: shock methods always shock the raw input column and "
            f"re-bake it through the recipe; perturb='baked' is not available "
            f"on a recipe workflow and the result is reported as perturb='raw'.",
            UserWarning,
            stacklevel=3,
        )
        return "raw"
    return perturb


# ---------------------------------------------------------------------- #
# OAT                                                                    #
# ---------------------------------------------------------------------- #


def run_oat(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "raw",
    shock_grid: Optional[Sequence[float]] = None,
    baseline: Optional[pd.DataFrame] = None,
    shock_type: str = "proportional",
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    """
    One-at-a-time sweep across a grid of fractional shocks.

    For each binding, each row in ``data`` has its primary column scaled by
    ``(1 + shock)`` for each value in ``shock_grid``, and the mean prediction
    at each shock level is recorded. ``shock_grid`` defaults to
    ``[-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]``.

    ``importance`` is the largest absolute effect on the grid and
    ``importance_std`` is the spread of the effects along the grid (not
    sampling noise). ``sign_elasticity`` holds the least-squares slope of
    effect against shock, in output units per unit fractional shock, not a
    unit-free elasticity; use ``method='elasticity'`` for that.

    ``shock_type`` sets what a shock value means: ``'proportional'``
    (default, ``x * (1 + shock)``, so the result depends on where the unit's
    zero sits), ``'additive'`` (``x + shock`` in the column's own units) or
    ``'sd'`` (``x + shock * sd(x)``, unit-free). ``baseline=`` is deprecated:
    pass the baseline rows as ``data``.
    """
    if shock_grid is None:
        shock_grid = (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2)

    _check_shock_type(shock_type)
    perturb = _shock_strategy(perturb, bridge, "oat")
    data_eval = _subsample(data, sample_size, random_state)
    data_eval = _resolve_baseline(data_eval, baseline, sample_size, random_state, "oat")

    baseline_pred = predict_from_fit(fit, bridge, data_eval)
    baseline_mean = float(np.mean(baseline_pred))

    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        if binding.is_deterministic or binding.primary_column not in data_eval.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        effects = []
        for shock in shock_grid:
            perturbed = data_eval.copy()
            perturbed[binding.primary_column] = _apply_shock(
                perturbed[binding.primary_column], shock, shock_type
            )
            pred = predict_from_fit(fit, bridge, perturbed)
            effect = float(np.mean(pred)) - baseline_mean
            effects.append(effect)

            curve_rows.append(
                {
                    "feature": binding.name,
                    "baked_feature": binding.name,
                    "observation_id": 0,
                    "feature_value": float(shock),
                    "effect": effect,
                    "n_samples": int(len(data_eval)),
                }
            )

        effects_arr = np.asarray(effects)
        # Slope of effect vs shock — a simple sign_elasticity proxy so the
        # OAT schema matches the canonical one documented in SensitivityResult
        # (feature, ..., sign_elasticity, ...). Uses a linear fit across the
        # shock grid; NaN when the grid is degenerate.
        shock_arr = np.asarray(shock_grid, dtype=float)
        if len(shock_arr) >= 2 and float(np.std(shock_arr)) > 0:
            slope = float(np.polyfit(shock_arr, effects_arr, 1)[0])
        else:
            slope = float("nan")
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": float(np.max(np.abs(effects_arr))),
                "importance_std": float(np.std(effects_arr)),
                "n_samples_used": int(len(data_eval)),
                "model": lbl,
                "direction": _direction_from_monotonic(effects_arr),
                "sign_elasticity": slope,
            }
        )

    return SensitivityResult(
        method="oat",
        perturb=perturb,
        scores=pd.DataFrame(score_rows),
        curves=pd.DataFrame(curve_rows) if curve_rows else None,
        metadata={
            "shock_grid": list(shock_grid),
            "shock_type": shock_type,
            "baseline_mean": baseline_mean,
            "sample_size": sample_size,
        },
    )


# ---------------------------------------------------------------------- #
# Tornado                                                                #
# ---------------------------------------------------------------------- #


def run_tornado(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "raw",
    shock_pct: float = 0.10,
    baseline: Optional[pd.DataFrame] = None,
    shock_type: str = "proportional",
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    """
    Symmetric ±shock_pct perturbation per feature.

    Returns one pair of curve rows per feature (``feature_value=-shock_pct``
    and ``feature_value=+shock_pct``) and a single score row whose
    ``importance`` is the total forecast gap between low and high.

    ``sign_elasticity`` holds the symmetric finite-difference slope
    ``(high - low) / (2 * shock_pct)``, in output units per unit fractional
    shock, not a unit-free elasticity; use ``method='elasticity'`` for that.

    ``shock_type`` is ``'proportional'`` (default), ``'additive'`` (units of
    the column) or ``'sd'`` (standard deviations); ``shock_pct`` is read in
    that unit. ``baseline=`` is deprecated: pass the baseline rows as ``data``.
    """
    _check_shock_type(shock_type)
    perturb = _shock_strategy(perturb, bridge, "tornado")
    data_eval = _subsample(data, sample_size, random_state)
    data_eval = _resolve_baseline(data_eval, baseline, sample_size, random_state, "tornado")
    baseline_pred = predict_from_fit(fit, bridge, data_eval)
    baseline_mean = float(np.mean(baseline_pred))

    curve_rows = []
    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        if binding.is_deterministic or binding.primary_column not in data_eval.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        low_data = data_eval.copy()
        low_data[binding.primary_column] = _apply_shock(
            low_data[binding.primary_column], -shock_pct, shock_type
        )
        low_pred = float(np.mean(predict_from_fit(fit, bridge, low_data)))
        low_delta = low_pred - baseline_mean

        high_data = data_eval.copy()
        high_data[binding.primary_column] = _apply_shock(
            high_data[binding.primary_column], shock_pct, shock_type
        )
        high_pred = float(np.mean(predict_from_fit(fit, bridge, high_data)))
        high_delta = high_pred - baseline_mean

        curve_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "observation_id": 0,
                "feature_value": -float(shock_pct),
                "effect": low_delta,
                "n_samples": int(len(data_eval)),
            }
        )
        curve_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "observation_id": 0,
                "feature_value": float(shock_pct),
                "effect": high_delta,
                "n_samples": int(len(data_eval)),
            }
        )

        gap = abs(high_delta - low_delta)
        direction = "+" if high_delta > low_delta else "-"
        # Symmetric finite-difference slope so the tornado rows share the
        # sign_elasticity schema column with the elasticity engine.
        slope = (high_delta - low_delta) / (2.0 * shock_pct) if shock_pct != 0 else float("nan")
        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": gap,
                "importance_std": float("nan"),
                "n_samples_used": int(len(data_eval)),
                "model": lbl,
                "direction": direction,
                "sign_elasticity": slope,
            }
        )

    return SensitivityResult(
        method="tornado",
        perturb=perturb,
        scores=pd.DataFrame(score_rows),
        curves=pd.DataFrame(curve_rows) if curve_rows else None,
        metadata={
            "shock_pct": shock_pct,
            "shock_type": shock_type,
            "baseline_mean": baseline_mean,
            "sample_size": sample_size,
        },
    )


# ---------------------------------------------------------------------- #
# Elasticity                                                             #
# ---------------------------------------------------------------------- #


def run_elasticity(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "raw",
    shock_pct: float = 0.01,
    baseline: Optional[pd.DataFrame] = None,
    shock_type: str = "proportional",
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    **_unused: Any,
) -> SensitivityResult:
    """
    Unit-free elasticity: ``(%Δoutput) / (%Δinput)`` at ±shock_pct.

    Elasticity > 1 means the forecast amplifies input changes; elasticity
    between 0 and 1 means it dampens them; elasticity < 0 means the response
    is inverse. The ``importance`` score is ``abs(elasticity)``.
    """
    _check_shock_type(shock_type)
    perturb = _shock_strategy(perturb, bridge, "elasticity")
    data_eval = _subsample(data, sample_size, random_state)
    data_eval = _resolve_baseline(data_eval, baseline, sample_size, random_state, "elasticity")
    baseline_pred_mean = float(np.mean(predict_from_fit(fit, bridge, data_eval)))

    # Elasticity is undefined at a zero baseline. Previously this branch
    # replaced the baseline with 1e-12, which produced huge spurious
    # elasticities (numerator / 1e-12). Return NaN importances + a
    # warning so the caller can see the baseline collapsed rather than
    # silently reporting a nonsense number.
    baseline_is_zero = abs(baseline_pred_mean) < 1e-12
    if baseline_is_zero:
        warnings.warn(
            "elasticity: baseline prediction mean is ~0; elasticities are "
            "undefined and will be reported as NaN. Pass rows whose mean "
            "prediction is non-zero as `data` to recover a meaningful result.",
            UserWarning,
            stacklevel=2,
        )

    score_rows = []
    lbl = model_label(fit)

    for binding in bindings:
        if binding.is_deterministic or binding.primary_column not in data_eval.columns:
            score_rows.append(_empty_score_row(binding.name, lbl))
            continue

        if baseline_is_zero:
            score_rows.append(
                {
                    "feature": binding.name,
                    "baked_feature": binding.name,
                    "importance": float("nan"),
                    "importance_std": float("nan"),
                    "n_samples_used": int(len(data_eval)),
                    "model": lbl,
                    "direction": None,
                    "sign_elasticity": float("nan"),
                }
            )
            continue

        low = data_eval.copy()
        low[binding.primary_column] = _apply_shock(
            low[binding.primary_column], -shock_pct, shock_type
        )
        high = data_eval.copy()
        high[binding.primary_column] = _apply_shock(
            high[binding.primary_column], shock_pct, shock_type
        )

        low_pred = float(np.mean(predict_from_fit(fit, bridge, low)))
        high_pred = float(np.mean(predict_from_fit(fit, bridge, high)))

        output_pct = (high_pred - low_pred) / baseline_pred_mean
        if shock_type == "proportional":
            input_pct = 2.0 * shock_pct
        else:
            # Additive and sd shocks move the input by a fixed amount, so the
            # relative input change is that amount over the column's mean level.
            level = float(np.nanmean(np.abs(data_eval[binding.primary_column])))
            moved = float(np.nanmean(high[binding.primary_column] - low[binding.primary_column]))
            input_pct = moved / level if level > _MULTIPLICATIVE_SHOCK_ABS_THRESHOLD else 0.0
        elasticity = output_pct / input_pct if input_pct != 0 else 0.0

        score_rows.append(
            {
                "feature": binding.name,
                "baked_feature": binding.name,
                "importance": float(abs(elasticity)),
                "importance_std": float("nan"),
                "n_samples_used": int(len(data_eval)),
                "model": lbl,
                "direction": "+" if elasticity > 0 else ("-" if elasticity < 0 else "mixed"),
                "sign_elasticity": float(elasticity),
            }
        )

    return SensitivityResult(
        method="elasticity",
        perturb=perturb,
        scores=pd.DataFrame(score_rows),
        curves=None,
        metadata={
            "shock_pct": shock_pct,
            "shock_type": shock_type,
            "baseline_mean": baseline_pred_mean,
            "sample_size": sample_size,
        },
    )


# ---------------------------------------------------------------------- #
# Helpers                                                                #
# ---------------------------------------------------------------------- #


def _subsample(
    data: pd.DataFrame, sample_size: Optional[int], random_state: Optional[int]
) -> pd.DataFrame:
    if sample_size is None or len(data) <= sample_size:
        return data
    return data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)


def _direction_from_monotonic(effects: np.ndarray) -> str:
    if len(effects) < 2:
        return "mixed"
    diffs = np.diff(effects)
    if np.all(diffs >= -1e-12):
        return "+"
    if np.all(diffs <= 1e-12):
        return "-"
    return "mixed"


def _empty_score_row(name: str, lbl: str) -> dict:
    return {
        "feature": name,
        "baked_feature": name,
        "importance": 0.0,
        "importance_std": float("nan"),
        "n_samples_used": 0,
        "model": lbl,
        "direction": None,
        "sign_elasticity": float("nan"),
    }
