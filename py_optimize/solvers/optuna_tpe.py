"""Optuna TPE for a scalar ``optimize_inputs`` search.

The import is inside the solver. A missing install raises ``ImportError``
naming the ``[optimize]`` extra.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from py_optimize.constraints import LinearConstraint, violation
from py_optimize.predict import predict_row
from py_optimize.search import EvaluationLog, ScoreFn, objective_score
from py_optimize.space import DecisionVar, decode_vector, encode_row, project_vector, search_bounds

_PENALTY = 1.0e6


def solve_optuna(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[LinearConstraint],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    max_evals: int,
    seed: Optional[int],
    drop_columns: Sequence[str],
    score_fn: Optional[ScoreFn],
) -> Tuple[EvaluationLog, str, bool, List[str]]:
    """Return ``(log, 'optuna', solver_success, warnings)``."""
    if score_fn is not None:
        raise ValueError("method='optuna' is only available for a scalar optimize_inputs search")
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "method='optuna' requires the optional [optimize] extra "
            "(pip install 'py-tidymodels2[optimize]')"
        ) from exc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log = EvaluationLog(variables)
    bounds = search_bounds(variables)

    def _suggest(trial: Any) -> np.ndarray:
        coords: List[float] = []
        for index, var in enumerate(variables):
            low, high = float(bounds[index][0]), float(bounds[index][1])
            if high <= low:
                coords.append(low)
                continue
            if var.kind in ("integer", "categorical"):
                coords.append(
                    float(trial.suggest_int(f"v{index}", int(np.ceil(low)), int(np.floor(high))))
                )
            else:
                coords.append(float(trial.suggest_float(f"v{index}", low, high)))
        return np.asarray(coords, dtype=float)

    def _trial(trial: Any) -> float:
        score, viol = _record(
            _suggest(trial),
            log,
            fit,
            base,
            variables,
            linear,
            callables,
            objective,
            target,
            fixed,
            drop_columns,
        )
        return float(score - _PENALTY * viol)

    sampler = optuna.samplers.TPESampler(seed=None if seed is None else int(seed))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(_baseline_params(base, variables, bounds))
    study.optimize(_trial, n_trials=int(max_evals), show_progress_bar=False)
    return log, "optuna", True, []


def _baseline_params(
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    bounds: Sequence[Tuple[float, float]],
) -> Dict[str, Any]:
    start = encode_row(base, variables)
    params: Dict[str, Any] = {}
    for index, var in enumerate(variables):
        low, high = float(bounds[index][0]), float(bounds[index][1])
        value = float(np.clip(start[index], low, high))
        if var.kind in ("integer", "categorical"):
            params[f"v{index}"] = int(np.rint(value))
        elif high > low:
            params[f"v{index}"] = value
    return params


def _record(
    vector: np.ndarray,
    log: EvaluationLog,
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[LinearConstraint],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Tuple[float, float]:
    projected = project_vector(np.asarray(vector, dtype=float), variables)
    values = decode_vector(projected, variables)
    row = dict(base)
    row.update(values)
    if fixed:
        row.update(fixed)
        values = dict(values)
        for key, val in fixed.items():
            if key in values:
                values[key] = val
    viol = float(violation(row, linear, callables))
    try:
        predicted = float(predict_row(fit, row, drop_columns=drop_columns))
        score = float(objective_score(predicted, objective, target))
    except Exception as exc:
        log.errors.append((dict(values), exc))
        log.append(values, np.nan, -np.inf, viol + 1.0)
        return -1.0e12, viol + 1.0
    log.append(values, predicted, score, viol)
    return score, viol
