"""Exact linear program for a prediction that is affine in the decision variables.

Used by ``method="auto"`` when the fit is ``linear_reg``, the objective is
minimize or maximize, constraints are linear, and finite differences of
``predict()`` agree at two interior points. Integer decisions use
``scipy.optimize.milp`` (SciPy >= 1.9). Categorical levels up to the
enumeration cap are solved as one linear program per combination.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import LinearConstraint, Bounds, linprog, milp

from py_optimize.constraints import LinearConstraint as UserLinear
from py_optimize.predict import predict_row
from py_optimize.search import CATEGORICAL_ENUM_CAP, _scipy_at_least
from py_optimize.space import DecisionVar, snap_integer

INFEASIBLE_LP = (
    "The linear constraints admit no point inside the bounds, so the exact "
    "linear program has no solution."
)

_SLOPE_RTOL = 1e-4
_SLOPE_ATOL = 1e-5


def solve_linear(
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[UserLinear],
    callables: Sequence[Any],
    objective: str,
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Tuple[Optional[Tuple[Dict[str, Any], float, str]], List[str]]:
    """Return ``((best_inputs, predicted, method), warnings)``.

    The solution is ``None`` when the linear program does not apply. Warnings
    explain a fallback whose cause is known: SciPy too old for ``milp``, too
    many categorical combinations, a decision variable with a single allowed
    value, a row ``predict()`` could not score, or linear constraints that no
    point inside the bounds satisfies. An empty warning list with a ``None``
    solution means the prediction was not affine, or this fit is not
    ``linear_reg``.
    """
    if objective not in ("maximize", "minimize"):
        return None, []
    if callables:
        return None, []
    if not is_linear_reg(fit):
        return None, []
    single = [var.name for var in variables if var.fixed]
    if single:
        # A fixed decision spec is easier to leave to the heuristic projection.
        return None, [
            f"Decision variable(s) {single} have a single allowed value, so the exact "
            "linear program does not apply. Pass them in fixed= instead to keep the "
            "exact solver."
        ]

    discrete = [var for var in variables if var.kind == "categorical"]
    numeric = [var for var in variables if var.kind != "categorical"]
    if discrete:
        grids = [list(var.levels or []) for var in discrete]
        n_combos = 1
        for levels in grids:
            n_combos *= max(len(levels), 1)
        if n_combos > CATEGORICAL_ENUM_CAP:
            return None, [
                "Categorical combinations exceed the enumeration cap "
                f"({CATEGORICAL_ENUM_CAP}); the exact linear program was not used."
            ]
        return _solve_over_categories(
            fit,
            baseline,
            numeric,
            discrete,
            grids,
            linear,
            objective,
            fixed,
            drop_columns,
        )
    return _solve_numeric(fit, baseline, numeric, linear, objective, fixed, drop_columns)


def is_linear_reg(fit: Any) -> bool:
    model_fit = getattr(fit, "fit", None)
    spec = getattr(model_fit, "spec", None) if model_fit is not None else None
    return getattr(spec, "model_type", None) == "linear_reg"


def _solve_over_categories(
    fit: Any,
    baseline: Dict[str, Any],
    numeric: Sequence[DecisionVar],
    discrete: Sequence[DecisionVar],
    grids: Sequence[Sequence[Any]],
    linear: Sequence[UserLinear],
    objective: str,
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Tuple[Optional[Tuple[Dict[str, Any], float, str]], List[str]]:
    names = [var.name for var in discrete]
    best: Optional[Tuple[Dict[str, Any], float, str]] = None
    best_score = -np.inf
    notes: List[str] = []
    for combo in itertools.product(*grids):
        locked = dict(fixed or {})
        locked.update(dict(zip(names, combo)))
        solved, combo_notes = _solve_numeric(
            fit, baseline, numeric, linear, objective, locked, drop_columns
        )
        for note in combo_notes:
            if note not in notes:
                notes.append(note)
        if solved is None:
            return None, notes
        values, predicted, method = solved
        values = dict(values)
        values.update(dict(zip(names, combo)))
        score = predicted if objective == "maximize" else -predicted
        if score > best_score:
            best_score = score
            best = (values, predicted, method)
    return best, notes


def _solve_numeric(
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[UserLinear],
    objective: str,
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Tuple[Optional[Tuple[Dict[str, Any], float, str]], List[str]]:
    if not variables:
        # Categories were locked by the caller; score that single row.
        row = dict(baseline)
        if fixed:
            row.update(fixed)
        try:
            predicted = predict_row(fit, row, drop_columns=drop_columns)
        except Exception as exc:
            locked = {key: row[key] for key in (fixed or {})}
            return None, [
                f"predict() failed on the candidate row {locked}, so the exact linear "
                f"program was not used ({type(exc).__name__}: {str(exc)[:200]})."
            ]
        values = {key: row[key] for key in (fixed or {})}
        return (values, float(predicted), "enumeration"), []

    slopes = _affine_slopes(fit, baseline, variables, fixed, drop_columns)
    if slopes is None:
        return None, []

    names = [var.name for var in variables]
    sign = -1.0 if objective == "maximize" else 1.0
    c = np.array([sign * slopes[name] for name in names], dtype=float)
    lo = np.array([float(var.low) for var in variables], dtype=float)
    hi = np.array([float(var.high) for var in variables], dtype=float)
    integrality = np.array([1 if var.kind == "integer" else 0 for var in variables], dtype=int)
    constraint = _scipy_constraint(linear, names, baseline, fixed)

    use_milp = bool(integrality.sum())
    if use_milp and not _scipy_at_least(1, 9):
        return None, [
            "SciPy is older than 1.9, so integer decisions use the heuristic " "instead of milp."
        ]
    try:
        if use_milp:
            kwargs: Dict[str, Any] = {
                "c": c,
                "integrality": integrality,
                "bounds": Bounds(lo, hi),
            }
            if constraint is not None:
                kwargs["constraints"] = constraint
            result = milp(**kwargs)
            method = "milp"
        else:
            bounds = list(zip(lo.tolist(), hi.tolist()))
            a_ub, b_ub = _linprog_inequalities(constraint)
            result = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
            method = "linprog"
    except Exception:
        return None, []
    if not getattr(result, "success", False) or result.x is None:
        if getattr(result, "status", None) == 2:
            return None, [INFEASIBLE_LP]
        return None, []

    values: Dict[str, Any] = {}
    for index, var in enumerate(variables):
        raw = float(result.x[index])
        if var.kind == "integer":
            values[var.name] = snap_integer(raw, var.low, var.high)
        else:
            values[var.name] = float(np.clip(raw, var.low, var.high))
    row = dict(baseline)
    row.update(values)
    if fixed:
        row.update(fixed)
        for key, val in fixed.items():
            if key in values:
                values[key] = val
    try:
        predicted = predict_row(fit, row, drop_columns=drop_columns)
    except Exception:
        return None, []
    return (values, float(predicted), method), []


def _affine_slopes(
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Optional[Dict[str, float]]:
    """Slopes of ``predict()`` if they match at two interior points."""
    probes = _probe_rows(baseline, variables, fixed)
    if probes is None:
        return None
    first = _slopes_at(fit, probes[0], variables, drop_columns)
    second = _slopes_at(fit, probes[1], variables, drop_columns)
    if first is None or second is None:
        return None
    for name in first:
        scale = max(1.0, abs(first[name]), abs(second[name]))
        if abs(first[name] - second[name]) > _SLOPE_ATOL + _SLOPE_RTOL * scale:
            return None
    return first


def _probe_rows(
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    fixed: Optional[Dict[str, Any]],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    left = dict(baseline)
    right = dict(baseline)
    if fixed:
        left.update(fixed)
        right.update(fixed)
    for var in variables:
        span = float(var.high) - float(var.low)
        if span <= 0:
            return None
        left[var.name] = float(var.low) + 0.25 * span
        right[var.name] = float(var.low) + 0.75 * span
    return left, right


def _slopes_at(
    fit: Any,
    row: Dict[str, Any],
    variables: Sequence[DecisionVar],
    drop_columns: Sequence[str],
) -> Optional[Dict[str, float]]:
    slopes: Dict[str, float] = {}
    try:
        base = predict_row(fit, row, drop_columns=drop_columns)
    except Exception:
        return None
    for var in variables:
        span = float(var.high) - float(var.low)
        step = max(1e-4, 0.05 * span)
        bumped = dict(row)
        bumped[var.name] = float(row[var.name]) + step
        if bumped[var.name] > float(var.high):
            bumped[var.name] = float(row[var.name]) - step
        delta = float(bumped[var.name]) - float(row[var.name])
        if abs(delta) < 1e-12:
            return None
        try:
            shifted = predict_row(fit, bumped, drop_columns=drop_columns)
        except Exception:
            return None
        slopes[var.name] = (shifted - base) / delta
    return slopes


def _scipy_constraint(
    linear: Sequence[UserLinear],
    names: Sequence[str],
    baseline: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
) -> Optional[LinearConstraint]:
    if not linear:
        return None
    rows: List[List[float]] = []
    lower: List[float] = []
    upper: List[float] = []
    held = dict(baseline)
    if fixed:
        held.update(fixed)
    for spec in linear:
        row = []
        constant = 0.0
        for name in names:
            row.append(float(spec.coef.get(name, 0.0)))
        for name, weight in spec.coef.items():
            if name in names:
                continue
            if name not in held:
                return None
            constant += float(weight) * float(held[name])
        rows.append(row)
        lower.append(-np.inf if spec.lb is None else float(spec.lb) - constant)
        upper.append(np.inf if spec.ub is None else float(spec.ub) - constant)
    return LinearConstraint(np.asarray(rows, dtype=float), np.asarray(lower), np.asarray(upper))


def _linprog_inequalities(
    constraint: Optional[LinearConstraint],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert a two-sided constraint into ``A_ub @ x <= b_ub``."""
    if constraint is None:
        return None, None
    matrix = np.atleast_2d(np.asarray(constraint.A, dtype=float))
    lower = np.asarray(constraint.lb, dtype=float).ravel()
    upper = np.asarray(constraint.ub, dtype=float).ravel()
    blocks = []
    limits = []
    for index in range(matrix.shape[0]):
        if np.isfinite(upper[index]):
            blocks.append(matrix[index])
            limits.append(upper[index])
        if np.isfinite(lower[index]):
            blocks.append(-matrix[index])
            limits.append(-lower[index])
    if not blocks:
        return None, None
    return np.vstack(blocks), np.asarray(limits, dtype=float)
