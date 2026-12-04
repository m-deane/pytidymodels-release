"""SLSQP and trust-constr on a scalar ``optimize_inputs`` search.

Both are SciPy. ``slsqp`` refuses a piecewise-constant fit because a
finite-difference step inside a flat cell has a zero gradient. ``trust_constr``
has no call-count claim. ``max_evals`` caps ``predict`` calls.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize

from py_optimize.constraints import LinearConstraint as UserLinear
from py_optimize.constraints import violation
from py_optimize.engines import surface_kind
from py_optimize.predict import predict_row
from py_optimize.search import EvaluationLog, ScoreFn, objective_score
from py_optimize.space import DecisionVar, decode_vector, encode_row, project_vector, search_bounds


class _CallBudget(Exception):
    """The objective asked for another ``predict`` after ``max_evals``."""


def solve_local(
    method: str,
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[UserLinear],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    max_evals: int,
    drop_columns: Sequence[str],
    score_fn: Optional[ScoreFn],
) -> Tuple[EvaluationLog, str, bool, List[str]]:
    """Return ``(log, method, solver_success, warnings)``."""
    if method == "slsqp" and surface_kind(fit) == "piecewise_constant":
        raise ValueError(
            "method='slsqp' cannot optimise a piecewise-constant fit: the "
            "finite-difference gradient is zero inside a cell. Use method='tree_milp' "
            "or method='differential_evolution'."
        )
    if any(var.kind == "categorical" for var in variables):
        raise ValueError(
            f"method={method!r} needs continuous or integer decisions; "
            "a categorical decision has no gradient."
        )
    if score_fn is not None:
        raise ValueError(f"method={method!r} is only available for a scalar optimize_inputs search")

    log = EvaluationLog(variables)
    remaining = {"left": int(max_evals)}

    def row_of(vector: np.ndarray) -> Tuple[Dict[str, Any], Dict[str, Any]]:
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
        return row, values

    def fun(vector: np.ndarray) -> float:
        if remaining["left"] <= 0:
            raise _CallBudget()
        remaining["left"] -= 1
        row, values = row_of(vector)
        viol = violation(row, linear, callables)
        try:
            predicted = predict_row(fit, row, drop_columns=drop_columns)
            score = objective_score(predicted, objective, target)
        except Exception as exc:
            log.errors.append((dict(values), exc))
            log.append(values, np.nan, -np.inf, viol + 1.0)
            return 1e12 + float(viol)
        log.append(values, float(predicted), float(score), float(viol))
        return float(-score)

    start = encode_row(base, variables)
    bounds = search_bounds(variables)
    box = Bounds([lo for lo, _hi in bounds], [hi for _lo, hi in bounds])
    scipy_constraints = _scipy_constraints(
        method, fun_row=row_of, linear=linear, callables=callables
    )
    options: Dict[str, Any] = {"maxiter": int(max_evals), "disp": False}
    scipy_method = "SLSQP" if method == "slsqp" else "trust-constr"
    if method == "slsqp":
        # A smooth GAM only needs a short run. The wrapper is the hard cap.
        options["maxiter"] = min(int(max_evals), 8)
        options["ftol"] = 1e-9
        options["eps"] = 1e-4
    else:
        options["gtol"] = 1e-8
    success = False
    try:
        result = minimize(
            fun,
            start,
            method=scipy_method,
            bounds=box,
            constraints=scipy_constraints or (),
            options=options,
        )
        success = bool(getattr(result, "success", False))
    except _CallBudget:
        success = False
    return log, method, success, []


def _scipy_constraints(
    method: str,
    fun_row: Callable[[np.ndarray], Tuple[Dict[str, Any], Dict[str, Any]]],
    linear: Sequence[UserLinear],
    callables: Sequence[Any],
) -> List[Any]:
    """Native SciPy constraints. Inequality form is ``g(x) >= 0``."""
    constraints: List[Any] = []
    for spec in linear:
        gap = _gap_function(fun_row, spec)
        if method == "slsqp":
            constraints.append({"type": "ineq", "fun": gap})
        else:
            constraints.append(NonlinearConstraint(gap, 0.0, np.inf))
    for fn in callables:

        def _g(vector: np.ndarray, fn: Any = fn) -> float:
            row, _values = fun_row(vector)
            return float(-fn(dict(row)))

        if method == "slsqp":
            constraints.append({"type": "ineq", "fun": _g})
        else:
            constraints.append(NonlinearConstraint(_g, 0.0, np.inf))
    return constraints


def _gap_function(
    fun_row: Callable[[np.ndarray], Tuple[Dict[str, Any], Dict[str, Any]]],
    spec: UserLinear,
) -> Callable[[np.ndarray], np.ndarray]:
    """One linear cap as a pair of ``>= 0`` inequalities."""

    def _values(vector: np.ndarray) -> np.ndarray:
        row, _decoded = fun_row(vector)
        gap: List[float] = []
        dot = 0.0
        for name, weight in spec.coef.items():
            dot += float(weight) * float(row[name])
        if spec.ub is not None:
            gap.append(float(spec.ub) - dot)
        if spec.lb is not None:
            gap.append(dot - float(spec.lb))
        return np.asarray(gap, dtype=float)

    return _values
