"""CMA-ES for a scalar ``optimize_inputs`` search.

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


def solve_cma(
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
    """Return ``(log, 'cma', solver_success, warnings)``."""
    if score_fn is not None:
        raise ValueError("method='cma' is only available for a scalar optimize_inputs search")
    if any(var.kind == "categorical" for var in variables):
        raise ValueError("method='cma' does not encode a categorical decision")
    try:
        import cma
    except ImportError as exc:
        raise ImportError(
            "method='cma' requires the optional [optimize] extra "
            "(pip install 'py-tidymodels2[optimize]')"
        ) from exc

    log = EvaluationLog(variables)
    bounds = search_bounds(variables)
    lower = [float(item[0]) for item in bounds]
    upper = [float(item[1]) for item in bounds]
    span = [max(high - low, 0.0) for low, high in zip(lower, upper)]
    sigma = float(np.mean(span)) / 4.0 if span else 0.3
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = 0.3
    # cma 4.x hits an uninitialized sigma vector when a bound-implied maxstd
    # fires. An infinite maxstd keeps the bound handler and skips that path.
    options = {
        "bounds": [lower, upper],
        "seed": 0 if seed is None else int(seed),
        "maxfevals": int(max_evals),
        "maxstd": np.inf,
        "minstd": 0.0,
        "verbose": -9,
    }
    strategy = cma.CMAEvolutionStrategy(encode_row(base, variables), sigma, options)

    def _cost(vector: np.ndarray) -> float:
        score, viol = _record(
            vector,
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
        return float(-score + _PENALTY * viol)

    budget = int(max_evals)
    while not strategy.stop() and len(log.rows) < budget:
        asked = [np.asarray(vector, dtype=float) for vector in strategy.ask()]
        if len(log.rows) + len(asked) > budget:
            for vector in asked:
                if len(log.rows) >= budget:
                    break
                _cost(vector)
            break
        strategy.tell(asked, [_cost(vector) for vector in asked])
    return log, "cma", True, []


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
