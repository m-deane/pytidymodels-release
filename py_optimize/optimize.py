"""``optimize_inputs`` and ``optimize_path``: search decision variables on a stored fit."""

from __future__ import annotations

import importlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy.optimize import linprog  # type: ignore[import-untyped]

from py_optimize.engines import SCALAR_ENGINES, refuse_non_scalar
from py_optimize.constraints import (
    CumulativeConstraint,
    LinearConstraint,
    RampConstraint,
    assert_known_columns,
    parse_constraints,
    parse_path_constraints,
    path_violation,
    violation,
)
from py_optimize.linear_exact import INFEASIBLE_LP, is_linear_reg, solve_linear
from py_optimize.predict import (
    NO_SIGNS_WARNING,
    assert_decision_allowed,
    assert_not_time_series,
    baseline_row,
    bounds_range_warnings,
    is_nested,
    point_frame,
    predict_row,
    prediction_path,
    score_horizon,
)
from py_optimize.result import OptimizeResult, empty_sign_check, python_scalar
from py_optimize.solvers.cma_es import solve_cma
from py_optimize.solvers.optuna_tpe import solve_optuna
from py_optimize.solvers.scipy_local import solve_local
from py_optimize.solvers.tree_milp import solve_tree_milp
from py_optimize.search import (
    FEASIBLE_ATOL,
    EvaluationLog,
    ScoreFn,
    _run_de,
    criterion_met,
    horizon_score,
    improvement_of,
    objective_score,
    optimize_variables,
    require_count,
    require_seed,
    risk_score,
)
from py_optimize.signs import build_sign_check, monotone_assignment, resolve_expected_signs
from py_optimize.space import (
    DecisionVar,
    decode_path,
    decode_vector,
    encode_path,
    encode_row,
    expand_path_vars,
    parse_decision_vars,
    project_vector,
    search_bounds,
)

_METHODS = ("auto", "differential_evolution", "linprog", "milp")
_INPUT_METHODS = _METHODS + SCALAR_ENGINES
_EXACT_METHODS = ("linprog", "milp")
_NOT_AFFINE = (
    "The fitted prediction is not affine in the decision variables, "
    "so method='auto' used the heuristic search."
)


def optimize_inputs(
    fit: Any,
    baseline: Any,
    decision_vars: Dict[str, Any],
    objective: str = "maximize",
    target: Optional[float] = None,
    constraints: Any = None,
    fixed: Optional[Dict[str, Any]] = None,
    method: str = "auto",
    n_starts: int = 8,
    max_evals: int = 200,
    seed: Optional[int] = None,
    group: Any = None,
    expected_signs: Optional[Dict[str, Any]] = None,
    _score_fn: Optional[ScoreFn] = None,
) -> OptimizeResult:
    """Search ``decision_vars`` on a fitted workflow without refitting it.

    Predictions always go through ``fit.predict()``, so the fitted formula or
    recipe is applied to each candidate. ``expected_signs`` is a
    ``{column: +1 | -1 | 0}`` map; when omitted, ``fit.expected_signs`` is
    read if that attribute is set. See ``docs/design/optimisation.md``.
    """
    if method not in _INPUT_METHODS:
        raise ValueError(
            f"method must be one of {_INPUT_METHODS}, got {method!r}. "
            "method='auto' selects linprog or milp when the fitted prediction "
            "is affine in the decision variables."
        )
    n_starts = require_count("n_starts", n_starts)
    max_evals = require_count("max_evals", max_evals)
    seed = require_seed(seed)
    # Validate the objective before any fit work so bad calls fail fast.
    objective_score(0.0, objective, target)

    if group is not None and not is_nested(fit):
        raise ValueError(
            "group= was passed but the fit has no per-group models. "
            "Omit group for a single workflow fit."
        )
    if is_nested(fit):
        return _optimize_nested(
            fit,
            baseline,
            decision_vars,
            objective,
            target,
            constraints,
            fixed,
            method,
            int(n_starts),
            int(max_evals),
            None if seed is None else int(seed),
            group,
            expected_signs,
            _score_fn,
        )
    return _optimize_one(
        fit,
        baseline,
        decision_vars,
        objective,
        target,
        constraints,
        fixed,
        method,
        int(n_starts),
        int(max_evals),
        None if seed is None else int(seed),
        drop_columns=(),
        expected_signs=expected_signs,
        score_fn=_score_fn,
    )


def _optimize_nested(
    fit: Any,
    baseline: Any,
    decision_vars: Dict[str, Any],
    objective: str,
    target: Optional[float],
    constraints: Any,
    fixed: Optional[Dict[str, Any]],
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    group: Any,
    expected_signs: Optional[Dict[str, Any]],
    score_fn: Optional[ScoreFn],
) -> OptimizeResult:
    if group is None:
        keys = list(fit.group_fits.keys())
    else:
        keys = [_resolve_group(fit, group)]
    drop = [fit.group_col] if getattr(fit, "group_col", None) else []
    baselines = _per_group(fit, baseline, keys, "baseline", rows=True)
    spaces = _per_group(fit, decision_vars, keys, "decision_vars")
    held = _per_group(fit, fixed, keys, "fixed")
    results = []
    for key in keys:
        sub = fit.group_fits[key]
        results.append(
            (
                key,
                _optimize_one(
                    sub,
                    baselines[key],
                    spaces[key],
                    objective,
                    target,
                    constraints,
                    held[key],
                    method,
                    n_starts,
                    max_evals,
                    seed,
                    drop_columns=drop,
                    expected_signs=expected_signs,
                    score_fn=score_fn,
                ),
            )
        )
    if group is not None:
        return results[0][1]
    return _stack_groups(results)


def _per_group(
    fit: Any, value: Any, keys: Sequence[Any], label: str, rows: bool = False
) -> Dict[Any, Any]:
    """Split a ``{group: value}`` argument, or repeat a shared one for every group.

    A dict counts as keyed by group only when every key names a fitted group.
    A baseline row has column names for keys, so it stays shared. ``rows=True``
    also requires every value to be a row (dict, Series or one-row frame).
    """
    shared = {key: value for key in keys}
    if not isinstance(value, dict) or not value:
        return shared
    resolved: Dict[Any, Any] = {}
    for name, item in value.items():
        try:
            resolved[_resolve_group(fit, name)] = item
        except ValueError:
            return shared
    if rows and not all(
        isinstance(item, (dict, pd.Series, pd.DataFrame)) for item in resolved.values()
    ):
        return shared
    missing = [key for key in keys if key not in resolved]
    if missing:
        raise ValueError(
            f"{label} is keyed by group but has no entry for group {missing[0]!r}. "
            f"Give every group an entry (missing: {missing})."
        )
    return {key: resolved[key] for key in keys}


def _resolve_group(fit: Any, group: Any) -> Any:
    if group in fit.group_fits:
        return group
    for key in fit.group_fits:
        if str(key) == str(group):
            return key
    available = list(fit.group_fits.keys())
    raise ValueError(f"group {group!r} was not fitted. Available groups: {available}")


def _stack_groups(results: Sequence[tuple]) -> OptimizeResult:
    rows: List[Dict[str, Any]] = []
    histories = []
    warnings: List[str] = []
    sign_frames = []
    best_inputs: Dict[str, Any] = {}
    baseline_inputs: Dict[str, Any] = {}
    for key, result in results:
        best_inputs[key] = {name: python_scalar(val) for name, val in result.best_inputs.items()}
        baseline_inputs[key] = {
            name: python_scalar(val) for name, val in (result.baseline_inputs or {}).items()
        }
        for name, value in result.best_inputs.items():
            rows.append(
                {
                    "group": key,
                    "variable": name,
                    "value": python_scalar(value),
                    "predicted": result.predicted,
                    "baseline_predicted": result.baseline_predicted,
                    "improvement": result.improvement,
                }
            )
        hist = result.history.copy()
        hist.insert(0, "group", key)
        histories.append(hist)
        for message in result.warnings:
            tagged = f"[{key}] {message}"
            if tagged not in warnings:
                warnings.append(tagged)
        if len(result.sign_check):
            frame = result.sign_check.copy()
            frame.insert(0, "group", key)
            sign_frames.append(frame)
    warnings.append(
        "predicted, baseline_predicted and improvement are NaN on a stacked group "
        "result, because a mean of per-group outcomes mixes units. Read by_group "
        "for each group's values, or pass group= for one group."
    )
    methods = {result.method for _key, result in results}
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=float("nan"),
        baseline_predicted=float("nan"),
        improvement=float("nan"),
        history=pd.concat(histories, ignore_index=True) if histories else pd.DataFrame(),
        n_evals=int(sum(result.n_evals for _key, result in results)),
        converged=all(result.converged for _key, result in results),
        method=next(iter(methods)) if len(methods) == 1 else "mixed",
        warnings=warnings,
        sign_check=pd.concat(sign_frames, ignore_index=True) if sign_frames else empty_sign_check(),
        by_group=pd.DataFrame(rows),
        solver_success=all(result.solver_success for _key, result in results),
        baseline_inputs=baseline_inputs,
    )


def _optimize_one(
    fit: Any,
    baseline: Any,
    decision_vars: Dict[str, Any],
    objective: str,
    target: Optional[float],
    constraints: Any,
    fixed: Optional[Dict[str, Any]],
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    drop_columns: Sequence[str],
    expected_signs: Optional[Dict[str, Any]] = None,
    score_fn: Optional[ScoreFn] = None,
) -> OptimizeResult:
    if method not in _INPUT_METHODS:
        raise ValueError(f"method must be one of {_INPUT_METHODS}, got {method!r}")
    variables = parse_decision_vars(decision_vars)
    names = [var.name for var in variables]
    if fixed:
        overlap = sorted(set(fixed) & set(names))
        if overlap:
            raise ValueError(
                f"columns {overlap} are in both decision_vars and fixed; "
                "a column cannot be searched and held constant"
            )
    assert_not_time_series(fit)
    assert_decision_allowed(fit, names)

    base = baseline_row(baseline)
    for column in drop_columns:
        # The group id is not a feature of the per-group model.
        base.pop(column, None)
    linear, callables = parse_constraints(constraints)
    known = list(base.keys()) + names + list((fixed or {}).keys())
    assert_known_columns(linear, known)
    signs = resolve_expected_signs(fit, expected_signs)
    input_warnings = _unknown_column_warnings(fit, names, fixed, drop_columns)
    input_warnings.extend(_sign_name_warnings(signs, names, base, fixed))
    input_warnings.extend(bounds_range_warnings(fit, variables))

    start = decode_vector(encode_row(base, variables), variables)
    input_warnings.extend(_projected_baseline_warnings(base, start, variables))
    origin = dict(base)
    origin.update(start)
    if fixed:
        origin.update(fixed)
    baseline_violation = violation(origin, linear, callables)
    if baseline_violation > FEASIBLE_ATOL:
        input_warnings.append(
            f"The baseline row violates the constraints (total violation "
            f"{baseline_violation:.4g}), so improvement is measured from an "
            "infeasible baseline."
        )
    try:
        if score_fn is None:
            baseline_predicted = predict_row(fit, origin, drop_columns=drop_columns)
        else:
            _baseline_score, baseline_predicted = score_fn(origin)
            baseline_predicted = float(baseline_predicted)
    except Exception as exc:
        raise ValueError(
            "predict() failed on the baseline row. baseline must include every "
            "column the fitted formula or recipe requires, other than decision_vars."
        ) from exc

    baseline_decisions = {name: python_scalar(value) for name, value in start.items()}
    log, search_method, solver_success, search_warnings = _search(
        fit,
        base,
        variables,
        linear,
        callables,
        objective,
        target,
        fixed,
        method,
        n_starts,
        max_evals,
        seed,
        drop_columns,
        signs,
        score_fn,
    )
    if search_method == "monotone_bound":
        # The declared sign chooses the bound even when the fitted slope disagrees.
        record = log.rows[-1]
        used_infeasible = not bool(record["feasible"])
    else:
        record, used_infeasible = log.best()
    best_inputs = {var.name: python_scalar(record[var.name]) for var in variables}
    predicted = float(record["predicted"])
    warnings = input_warnings + list(search_warnings)
    if log.errors:
        values, exc = log.errors[0]
        warnings.append(
            f"predict() failed on {len(log.errors)} candidate row(s), which were "
            f"recorded as infeasible. First failure at {values}: "
            f"{type(exc).__name__}: {str(exc)[:200]}"
        )
    if not signs and NO_SIGNS_WARNING not in warnings:
        warnings.append(NO_SIGNS_WARNING)
    if used_infeasible:
        warnings.append(
            "No feasible candidate was evaluated; the returned row is the least "
            "violating point and converged is False."
        )
    finite = search_method in ("enumeration", "monotone_bound", "linprog", "milp")
    reported_success = bool(solver_success or finite)
    improvement = improvement_of(predicted, float(baseline_predicted), objective, target)
    if search_method == "monotone_bound" and improvement < 0:
        free = [var.name for var in variables if not var.fixed]
        warnings.append(
            f"The expected sign for {free[0]!r} chose a bound that the fit predicts is "
            f"worse than the baseline (improvement {improvement:.4g}); the declared sign "
            "disagrees with the fitted model."
        )
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=predicted,
        baseline_predicted=float(baseline_predicted),
        improvement=improvement,
        history=log.frame(),
        n_evals=len(log.rows),
        converged=bool(
            (not used_infeasible) and criterion_met(objective, predicted, target, reported_success)
        ),
        method=search_method,
        warnings=warnings,
        sign_check=build_sign_check(variables, baseline_decisions, best_inputs, signs),
        by_group=None,
        solver_success=reported_success,
        baseline_inputs=baseline_decisions,
    )


def _training_columns(fit: Any) -> Optional[set]:
    """Raw columns the fit was trained on, when the workflow kept them."""
    data = getattr(fit, "training_data", None)
    if isinstance(data, pd.DataFrame):
        return {str(column) for column in data.columns}
    return None


def _unknown_column_warnings(
    fit: Any,
    names: Sequence[str],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> List[str]:
    """Warn about decision or fixed columns the fit never saw in training."""
    columns = _training_columns(fit)
    if columns is None:
        return []
    skip = set(drop_columns)
    out: List[str] = []
    for label, keys in (("decision_vars", names), ("fixed", list((fixed or {}).keys()))):
        unknown = [key for key in keys if str(key) not in columns and key not in skip]
        if unknown:
            out.append(
                f"{label} names column(s) {unknown} that are not in the fit's training "
                "data, so predict() does not read them and they cannot move the "
                "prediction. Check the spelling."
            )
    return out


def _sign_name_warnings(
    signs: Optional[Dict[str, int]],
    names: Sequence[str],
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
) -> List[str]:
    """Warn when expected signs cannot reach the sign check."""
    if not signs:
        return []
    known = set(names) | set(base) | set(fixed or {})
    unknown = [name for name in signs if name not in known]
    out: List[str] = []
    if unknown:
        out.append(
            f"expected_signs names column(s) {unknown} that are neither decision "
            "variables nor baseline or fixed columns; those signs were ignored."
        )
    if not any(name in signs for name in names):
        out.append(
            "expected_signs covers none of the decision variables, so sign_check is "
            "empty and no sign was checked."
        )
    return out


def _projected_baseline_warnings(
    base: Dict[str, Any], start: Dict[str, Any], variables: Sequence[Any]
) -> List[str]:
    """Warn when a baseline lever value had to be moved onto its bounds or levels."""
    out: List[str] = []
    for var in variables:
        raw = base.get(var.name, None)
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            continue
        moved = start[var.name]
        if var.kind == "categorical":
            same = raw in list(var.levels)
            if not same:
                try:
                    same = float(raw) == float(moved)
                except (TypeError, ValueError):
                    same = False
        else:
            try:
                same = float(raw) == float(moved)
            except (TypeError, ValueError):
                same = False
        if not same:
            out.append(
                f"The baseline value {raw!r} for {var.name!r} is outside its decision "
                f"bounds or levels, so baseline_predicted and improvement are scored "
                f"at {python_scalar(moved)!r} instead."
            )
    return out


def _search(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[Any],
    linear: Sequence[Any],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    drop_columns: Sequence[str],
    signs: Optional[Dict[str, int]],
    score_fn: Optional[ScoreFn],
) -> tuple:
    """Return ``(log, method, solver_success, warnings)``."""
    warnings: List[str] = []
    if score_fn is not None and method in SCALAR_ENGINES:
        refuse_non_scalar(method)
    if method in ("slsqp", "trust_constr"):
        return solve_local(
            method,
            fit,
            base,
            variables,
            linear,
            callables,
            objective,
            target,
            fixed,
            max_evals,
            drop_columns,
            score_fn,
        )
    if method == "optuna":
        return solve_optuna(
            fit,
            base,
            variables,
            linear,
            callables,
            objective,
            target,
            fixed,
            max_evals,
            seed,
            drop_columns,
            score_fn,
        )
    if method == "cma":
        return solve_cma(
            fit,
            base,
            variables,
            linear,
            callables,
            objective,
            target,
            fixed,
            max_evals,
            seed,
            drop_columns,
            score_fn,
        )
    if method in ("auto", "tree_milp") and score_fn is None:
        assignment = solve_tree_milp(
            fit,
            base,
            variables,
            linear,
            callables,
            objective,
            required=method == "tree_milp",
        )
        if assignment is not None:
            logged = _try_log_exact(
                fit,
                base,
                variables,
                assignment,
                linear,
                callables,
                objective,
                target,
                fixed,
                drop_columns,
                score_fn,
            )
            if logged is None:
                raise ValueError("method='tree_milp' solved a point that predict() could not score")
            _record, used_infeasible = logged.best()
            if used_infeasible:
                raise ValueError("method='tree_milp' returned a row that violates a constraint")
            return logged, "tree_milp", True, warnings

    has_constraints = bool(linear or callables)
    if method == "auto" and score_fn is None:
        shortcut = monotone_assignment(variables, signs, objective, has_constraints)
        if shortcut is not None:
            disagreement = _sign_disagreement(fit, base, variables, signs, fixed, drop_columns)
            if disagreement is not None:
                warnings.append(disagreement)
                shortcut = None
        if shortcut is not None:
            log = EvaluationLog(variables)
            _record_assignment(
                log,
                fit,
                base,
                variables,
                {},
                linear,
                callables,
                objective,
                target,
                fixed,
                drop_columns,
                score_fn,
            )
            _record_assignment(
                log,
                fit,
                base,
                variables,
                shortcut,
                linear,
                callables,
                objective,
                target,
                fixed,
                drop_columns,
                score_fn,
            )
            return log, "monotone_bound", True, warnings

    solved = None
    lp_warnings: List[str] = []
    try_exact = score_fn is None and method in ("auto",) + _EXACT_METHODS
    if try_exact:
        solved, lp_warnings = solve_linear(
            fit, base, variables, linear, callables, objective, fixed, drop_columns
        )
        if solved is not None and not _exact_method_ok(method, solved[2]):
            if method in _EXACT_METHODS:
                raise ValueError(
                    f"method={method!r} does not apply to this problem "
                    f"(the exact solver would use {solved[2]!r})."
                )
            solved = None
        if solved is None and method in _EXACT_METHODS:
            detail = "; ".join(lp_warnings) or (
                "it needs a linear_reg fit, objective 'minimize' or 'maximize', "
                "no callable constraints, and a prediction that is affine in "
                "the decision variables"
            )
            raise ValueError(f"method={method!r} does not apply: {detail}")
        if solved is not None:
            logged = _try_log_exact(
                fit,
                base,
                variables,
                solved[0],
                linear,
                callables,
                objective,
                target,
                fixed,
                drop_columns,
                score_fn,
            )
            if logged is None:
                if method in _EXACT_METHODS:
                    raise ValueError(
                        f"method={method!r} solved a point that predict() could not score"
                    )
                solved = None
            else:
                _record, used_infeasible = logged.best()
                if used_infeasible:
                    if method in _EXACT_METHODS:
                        raise ValueError(
                            f"method={method!r} returned a row that violates a constraint"
                        )
                    solved = None
                    logged = None
                else:
                    return logged, solved[2], True, warnings

    if (
        method == "auto"
        and score_fn is None
        and is_linear_reg(fit)
        and objective in ("maximize", "minimize")
        and not callables
    ):
        if lp_warnings:
            warnings.extend(lp_warnings)
        else:
            warnings.append(_NOT_AFFINE)

    log, search_method, solver_success, de_warnings = optimize_variables(
        fit,
        base,
        variables,
        linear,
        callables,
        objective,
        target,
        fixed,
        n_starts,
        max_evals,
        seed,
        drop_columns,
        score_fn=score_fn,
    )
    warnings.extend(de_warnings)
    return log, search_method, solver_success, warnings


def _sign_disagreement(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[Any],
    signs: Optional[Dict[str, int]],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
) -> Optional[str]:
    """Return a warning when the fit moves against the declared sign, else None.

    The monotone shortcut trusts the sign, so it is checked at the lower
    bound, the midpoint and the upper bound. Any step against the declared
    direction cancels the shortcut and the caller runs the search instead.
    """
    var = next(v for v in variables if not v.fixed)
    sign = int((signs or {}).get(var.name, 0))
    start = decode_vector(encode_row(base, variables), variables)
    points = [float(var.low), 0.5 * (float(var.low) + float(var.high)), float(var.high)]
    predictions = []
    for value in points:
        row = dict(base)
        row.update(start)
        row[var.name] = value
        if fixed:
            row.update(fixed)
        predictions.append(predict_row(fit, row, drop_columns=drop_columns))
    scale = max(1.0, max(abs(p) for p in predictions))
    steps = [after - before for before, after in zip(predictions, predictions[1:])]
    if all(sign * step >= -1e-9 * scale for step in steps):
        return None
    return (
        f"The expected sign for {var.name!r} ({sign:+d}) disagrees with the fitted model, "
        f"which predicts {predictions[0]:.4g} at {points[0]:g}, {predictions[1]:.4g} at "
        f"{points[1]:g} and {predictions[2]:.4g} at {points[2]:g}. The declared sign was "
        "not used as a shortcut, so the search ran instead."
    )


def _exact_method_ok(requested: str, solved_method: str) -> bool:
    if requested == "auto":
        return True
    if requested == solved_method:
        return True
    # A category-only linear model is scored by exhaustive enumeration.
    return requested == "linprog" and solved_method == "enumeration"


def _try_log_exact(
    fit: Any,
    base: Dict[str, Any],
    variables: Sequence[Any],
    assignment: Dict[str, Any],
    linear: Sequence[Any],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
    score_fn: Optional[ScoreFn],
) -> Optional[EvaluationLog]:
    log = EvaluationLog(variables)
    try:
        _record_assignment(
            log,
            fit,
            base,
            variables,
            {},
            linear,
            callables,
            objective,
            target,
            fixed,
            drop_columns,
            score_fn,
        )
        _record_assignment(
            log,
            fit,
            base,
            variables,
            assignment,
            linear,
            callables,
            objective,
            target,
            fixed,
            drop_columns,
            score_fn,
        )
    except Exception:
        return None
    return log


def _record_assignment(
    log: EvaluationLog,
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[Any],
    assignment: Dict[str, Any],
    linear: Sequence[Any],
    callables: Sequence[Any],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
    score_fn: Optional[ScoreFn],
) -> None:
    values = decode_vector(encode_row(baseline, variables), variables)
    values.update(assignment)
    row = dict(baseline)
    row.update(values)
    if fixed:
        row.update(fixed)
        for key, val in fixed.items():
            if key in values:
                values[key] = val
    viol = violation(row, linear, callables)
    if score_fn is None:
        predicted = predict_row(fit, row, drop_columns=drop_columns)
        score = objective_score(predicted, objective, target)
    else:
        score, predicted = score_fn(row)
        score = float(score)
        predicted = float(predicted)
    log.append(values, float(predicted), float(score), float(viol))


_PATH_OBJECTIVES = ("maximize", "minimize", "target", "quantile", "cvar")
_PATH_REDUCERS = ("sum", "mean", "last")
_SLOPE_RTOL = 1e-4
_SLOPE_ATOL = 1e-5
_MISSING_FORECAST = (
    "scorer='forecast' needs py_optimize.forecast_score.make_forecast_score_fn, "
    "which is not available yet."
)
_MISSING_ROLL = (
    "roll_forward=True needs py_optimize.roll_forward.make_roll_forward_score_fn, "
    "which is not available yet."
)


def optimize_path(
    fit: Any,
    new_data: Any,
    decision_vars: Dict[str, Any],
    objective: str = "maximize",
    reduce: str = "sum",
    target: Optional[float] = None,
    constraints: Any = None,
    fixed: Optional[Dict[str, Any]] = None,
    method: str = "auto",
    n_starts: int = 8,
    max_evals: int = 200,
    seed: Optional[int] = None,
    group: Any = None,
    expected_signs: Optional[Dict[str, Any]] = None,
    scorer: str = "predict",
    roll_forward: bool = False,
    quantile: Optional[float] = None,
    alpha: Optional[float] = None,
    conf_level: Optional[float] = None,
    history: Optional[pd.DataFrame] = None,
) -> OptimizeResult:
    """Search a decision path across ``new_data`` without refitting ``fit``.

    Each candidate is a horizon-length frame built with ``decode_path``.
    Row constraints and ramp / cumulative constraints are scored together.
    ``scorer="predict"`` still refuses raw-path forecast engines. ``scorer="forecast"``
    and ``roll_forward=True`` call their helpers when those modules exist.
    ``conf_level`` is forwarded to the forecast scorer. ``None`` leaves that
    scorer on the point path.

    ``history`` only applies with ``roll_forward=True``: trailing raw rows (outcome
    included) from before the horizon. A fit whose recipe builds an outcome lag with
    ``step_lag`` needs it, because one row cannot produce a lag; each step is scored as
    the last row of ``history`` plus the horizon rows so far, with earlier predictions
    in the outcome column. A formula fit rolls its ``<outcome>_lag_<n>`` columns by name
    (one ``UserWarning`` names them). ``history`` without ``roll_forward=True``, or on a
    fit with no recipe lag, raises ``ValueError``.
    """
    if history is not None and not roll_forward:
        raise ValueError("history= is only used with roll_forward=True")
    _validate_path_call(
        method, n_starts, max_evals, seed, objective, target, reduce, scorer, quantile, alpha
    )
    template = _horizon_frame(new_data)
    if group is not None and not is_nested(fit):
        raise ValueError(
            "group= was passed but the fit has no per-group models. "
            "Omit group for a single workflow fit."
        )
    if is_nested(fit):
        if group is None:
            raise ValueError(
                "optimize_path does not stack nested groups. Pass group= to select one "
                "fitted group. Shared budgets are not part of optimize_path."
            )
        key = _resolve_group(fit, group)
        drop = [fit.group_col] if getattr(fit, "group_col", None) else []
        return _optimize_path_one(
            fit.group_fits[key],
            template,
            decision_vars,
            objective,
            reduce,
            target,
            constraints,
            fixed,
            method,
            int(n_starts),
            int(max_evals),
            None if seed is None else int(seed),
            expected_signs,
            scorer,
            bool(roll_forward),
            quantile,
            alpha,
            conf_level,
            drop_columns=drop,
            history=history,
        )
    return _optimize_path_one(
        fit,
        template,
        decision_vars,
        objective,
        reduce,
        target,
        constraints,
        fixed,
        method,
        int(n_starts),
        int(max_evals),
        None if seed is None else int(seed),
        expected_signs,
        scorer,
        bool(roll_forward),
        quantile,
        alpha,
        conf_level,
        drop_columns=(),
        history=history,
    )


def _validate_path_call(
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    objective: str,
    target: Optional[float],
    reduce: str,
    scorer: str,
    quantile: Optional[float],
    alpha: Optional[float],
) -> None:
    refuse_non_scalar(method)
    path_methods = tuple(name for name in _METHODS if name != "milp")
    if method not in path_methods:
        if method == "milp":
            raise ValueError(
                "method='milp' does not apply to optimize_path. "
                "The horizon exact solver is continuous: use method='linprog' when the "
                "prediction is affine in the decision variables, or method='auto'."
            )
        raise ValueError(
            f"method must be one of {path_methods}, got {method!r}. "
            "method='auto' selects linprog when the fitted prediction "
            "is affine in the decision variables."
        )
    require_count("n_starts", n_starts)
    require_count("max_evals", max_evals)
    require_seed(seed)
    if reduce not in _PATH_REDUCERS:
        raise ValueError("reduce must be 'sum', 'mean', or 'last', got " + repr(reduce))
    if scorer not in ("predict", "forecast"):
        raise ValueError("scorer must be 'predict' or 'forecast', got " + repr(scorer))
    if objective not in _PATH_OBJECTIVES:
        raise ValueError(
            "objective must be 'maximize', 'minimize', 'target', 'quantile', or 'cvar', got "
            + repr(objective)
        )
    if objective in ("maximize", "minimize", "target"):
        objective_score(0.0, objective, target)
    if objective == "quantile" and quantile is None:
        raise ValueError("objective='quantile' requires quantile=")
    if objective == "cvar" and alpha is None:
        raise ValueError(
            "objective='cvar' requires alpha= in (0, 1] and a prediction path. "
            "It is not treated as maximize."
        )


def _horizon_frame(new_data: Any) -> pd.DataFrame:
    """Copy ``new_data`` or reject a horizon with no steps."""
    if new_data is None:
        raise ValueError("new_data horizon must include at least one step.")
    if isinstance(new_data, pd.DataFrame):
        frame = new_data.copy()
    else:
        try:
            frame = pd.DataFrame(new_data)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "new_data horizon must be a row frame with at least one step."
            ) from exc
    if len(frame) < 1:
        raise ValueError("new_data horizon must include at least one step; got a horizon of 0.")
    return frame.reset_index(drop=True)


def _load_optional_helper(module: str, name: str) -> Optional[Callable[..., Any]]:
    """Import ``module.name``, or return None when that module itself is missing.

    The forecast and roll-forward helpers load only when ``optimize_path``
    asks for them. Only a ``ModuleNotFoundError`` naming ``module`` counts as
    missing; an import error raised from inside the module (a broken
    dependency) propagates instead of reading as "not available yet".
    """
    try:
        imported = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            return None
        raise
    helper = getattr(imported, name, None)
    if not callable(helper):
        return None
    return cast(Callable[..., Any], helper)


def _external_path_scorer(
    fit: Any,
    new_data: pd.DataFrame,
    reduce: str,
    scorer: str,
    roll_forward: bool,
    conf_level: Optional[float] = None,
    history: Optional[pd.DataFrame] = None,
) -> Optional[Callable[..., Any]]:
    """Return a path score callable, or None when ``scorer='predict'``."""
    if roll_forward:
        factory = _load_optional_helper("py_optimize.roll_forward", "make_roll_forward_score_fn")
        if factory is None:
            raise ValueError(_MISSING_ROLL)
        assert_not_time_series(fit, allow_horizon=True)
        return cast(Callable[..., Any], factory(fit, new_data, reduce=reduce, history=history))
    if scorer == "forecast":
        factory = _load_optional_helper("py_optimize.forecast_score", "make_forecast_score_fn")
        if factory is None:
            raise ValueError(_MISSING_FORECAST)
        assert_not_time_series(fit, allow_horizon=True)
        return cast(
            Callable[..., Any],
            factory(fit, new_data, reduce=reduce, conf_level=conf_level),
        )
    # Default predict scoring keeps today's raw-path refusal.
    assert_not_time_series(fit)
    return None


def _optimize_path_one(
    fit: Any,
    template: pd.DataFrame,
    decision_vars: Dict[str, Any],
    objective: str,
    reduce: str,
    target: Optional[float],
    constraints: Any,
    fixed: Optional[Dict[str, Any]],
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    expected_signs: Optional[Dict[str, Any]],
    scorer: str,
    roll_forward: bool,
    quantile: Optional[float],
    alpha: Optional[float],
    conf_level: Optional[float],
    drop_columns: Sequence[str],
    history: Optional[pd.DataFrame] = None,
) -> OptimizeResult:
    external = _external_path_scorer(
        fit, template, reduce, scorer, roll_forward, conf_level, history
    )
    variables = expand_path_vars(decision_vars, horizon=len(template))
    names = list(dict.fromkeys(var.name for var in variables))
    if fixed:
        overlap = sorted(set(fixed) & set(names))
        if overlap:
            raise ValueError(
                f"columns {overlap} are in both decision_vars and fixed; "
                "a column cannot be searched and held constant"
            )
    assert_decision_allowed(fit, names)
    rolled_lags = sorted(set(names) & set(getattr(external, "rolled_columns", ())))
    if rolled_lags:
        raise ValueError(
            f"{rolled_lags} are derived from the outcome and cannot be decision variables"
        )
    linear, callables, path_constraints = _split_path_constraints(constraints)
    known = list(template.columns) + names + list((fixed or {}).keys())
    assert_known_columns(linear, known)
    signs = resolve_expected_signs(fit, expected_signs)
    warnings = _unknown_column_warnings(fit, names, fixed, drop_columns)
    warnings.extend(_sign_name_warnings(signs, names, template.iloc[0].to_dict(), fixed))
    warnings.extend(bounds_range_warnings(fit, variables))

    log = _PathLog(variables)

    def reduced_at(vector: np.ndarray) -> float:
        frame = _candidate_frame(vector, variables, template, fixed)
        _score, predicted, _points = _score_path_frame(
            fit, frame, objective, reduce, target, quantile, alpha, external, drop_columns
        )
        return float(predicted)

    def evaluate(vector: np.ndarray) -> float:
        frame = _candidate_frame(vector, variables, template, fixed)
        viol = path_violation(frame, linear, callables, path_constraints)
        values = _labeled_values(frame, variables)
        try:
            score, predicted, points = _score_path_frame(
                fit, frame, objective, reduce, target, quantile, alpha, external, drop_columns
            )
        except Exception as failure:
            log.errors.append((dict(values), failure))
            log.append(values, frame, np.nan, -np.inf, viol + 1.0)
            return 1e12 + float(viol)
        log.append(values, frame, predicted, score, viol, points)
        return float(-score + 1e6 * viol)

    origin = encode_path(template, variables)
    try:
        evaluate(origin)
    except Exception as baseline_error:
        raise ValueError(
            "predict() failed on the baseline path. new_data must include every "
            "column the fitted formula or recipe requires, other than decision_vars."
        ) from baseline_error
    baseline_record = log.rows[0]
    if not np.isfinite(baseline_record["predicted"]):
        detail = ""
        if log.errors:
            _values, failure = log.errors[0]
            detail = f" {type(failure).__name__}: {failure}"
        raise ValueError(
            "predict() failed on the baseline path. new_data must include every "
            "column the fitted formula or recipe requires, other than decision_vars." + detail
        )
    baseline_predicted = float(baseline_record["predicted"])
    baseline_violation = float(baseline_record["violation"])
    if baseline_violation > FEASIBLE_ATOL:
        warnings.append(
            f"The baseline path violates the constraints (total violation "
            f"{baseline_violation:.4g}), so improvement is measured from an "
            "infeasible baseline."
        )
    baseline_values = {
        var.name: baseline_record[var.path_label] for var in variables if var.step in (None, 0)
    }

    search_method = "differential_evolution+polish"
    solver_success = False
    tried_exact = external is None and method in ("auto",) + _EXACT_METHODS
    if tried_exact and objective in ("maximize", "minimize") and not callables:
        solved, lp_warnings = _solve_path_lp(
            fit,
            variables,
            template,
            fixed,
            linear,
            path_constraints,
            objective,
            reduced_at,
            drop_columns,
        )
        if solved is None and method == "auto" and not lp_warnings and is_linear_reg(fit):
            lp_warnings = [_NOT_AFFINE]
        warnings.extend(lp_warnings)
        if solved is not None:
            evaluate(solved)
            _record, used_infeasible = log.best()
            if not used_infeasible:
                search_method = "linprog"
                solver_success = True
            elif method in _EXACT_METHODS:
                raise ValueError(f"method={method!r} returned a path that violates a constraint")
        elif method in _EXACT_METHODS:
            detail = "; ".join(lp_warnings) or (
                "it needs a linear_reg fit, objective 'minimize' or 'maximize', "
                "no callable constraints, and a prediction that is affine in "
                "the decision path"
            )
            raise ValueError(f"method={method!r} does not apply: {detail}")

    if search_method != "linprog":
        bounds = search_bounds(variables)
        evaluate(np.array([lo for lo, _hi in bounds], dtype=float))
        evaluate(np.array([hi for _lo, hi in bounds], dtype=float))
        _polished, solver_success, de_warnings = _run_de(
            evaluate, variables, origin, n_starts, max_evals, seed
        )
        warnings.extend(de_warnings)
        search_method = "differential_evolution+polish"

    record, used_infeasible = log.best()
    best_frame = log.frames[int(record["eval"])].reset_index(drop=True)
    best_inputs = {var.path_label: python_scalar(record[var.path_label]) for var in variables}
    predicted = float(record["predicted"])
    if log.errors:
        values, failure = log.errors[0]
        warnings.append(
            f"predict() failed on {len(log.errors)} candidate path(s), which were "
            f"recorded as infeasible. First failure at {values}: "
            f"{type(failure).__name__}: {str(failure)[:200]}"
        )
    if not signs and NO_SIGNS_WARNING not in warnings:
        warnings.append(NO_SIGNS_WARNING)
    if used_infeasible:
        warnings.append(
            "No feasible candidate was evaluated; the returned row is the least "
            "violating point and converged is False."
        )
    named_best = {
        var.name: best_inputs[var.path_label] for var in variables if var.step in (None, 0)
    }
    step0 = [var for var in variables if var.step in (None, 0)]
    if objective == "cvar":
        improvement = improvement_of(predicted, baseline_predicted, "minimize", None)
    elif objective == "quantile":
        improvement = improvement_of(predicted, baseline_predicted, "maximize", None)
    else:
        improvement = improvement_of(predicted, baseline_predicted, objective, target)
    finite = search_method in ("linprog", "milp", "enumeration")
    reported_success = bool(solver_success or finite)
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=predicted,
        baseline_predicted=baseline_predicted,
        improvement=improvement,
        history=log.frame(),
        n_evals=len(log.rows),
        converged=bool(
            (not used_infeasible) and criterion_met(objective, predicted, target, reported_success)
        ),
        method=search_method,
        warnings=warnings,
        sign_check=build_sign_check(step0, baseline_values, named_best, signs),
        by_group=None,
        best_path=best_frame,
        solver_success=reported_success,
        baseline_inputs={
            var.path_label: python_scalar(baseline_record[var.path_label]) for var in variables
        },
        path_predictions=log.points[int(record["eval"])],
    )


def _split_path_constraints(
    constraints: Any,
) -> Tuple[List[LinearConstraint], List[Any], List[Any]]:
    """Send ramp and cumulative dicts to the path parser; keep the rest row-wise."""
    if constraints is None:
        linear, callables = parse_constraints(None)
        return linear, callables, []
    items = list(constraints) if isinstance(constraints, (list, tuple)) else [constraints]
    row_items: List[Any] = []
    path_items: List[Any] = []
    for item in items:
        if isinstance(item, dict) and item.get("type") in {"ramp", "cumulative"}:
            path_items.append(item)
        else:
            row_items.append(item)
    linear, callables = parse_constraints(row_items or None)
    return linear, callables, parse_path_constraints(path_items or None)


def _candidate_frame(
    vector: np.ndarray,
    variables: Sequence[DecisionVar],
    template: pd.DataFrame,
    fixed: Optional[Dict[str, Any]],
) -> pd.DataFrame:
    """Project a search vector and overlay ``fixed`` on the horizon template.

    ``decode_vector`` keys by ``DecisionVar.name`` and would collapse every
    step of a column. ``decode_path`` keeps one value per step.
    """
    projected = project_vector(np.asarray(vector, dtype=float), variables)
    frame = decode_path(projected, variables, new_data=template)
    if not fixed:
        return frame
    out = frame.copy()
    for key, value in fixed.items():
        out[key] = value
    return out


def _labeled_values(frame: pd.DataFrame, variables: Sequence[DecisionVar]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for var in variables:
        step = 0 if var.step is None else int(var.step)
        values[var.path_label] = python_scalar(frame.iloc[step][var.name])
    return values


def _score_prediction_frame(
    predicted_frame: pd.DataFrame,
    objective: str,
    reduce: str,
    target: Optional[float],
    quantile: Optional[float],
    alpha: Optional[float],
) -> Tuple[float, float]:
    """Return ``(higher_is_better_score, reported_prediction)`` for one path."""
    if objective in ("maximize", "minimize", "target"):
        reduced = score_horizon(predicted_frame, reduce=reduce)
        score = horizon_score(predicted_frame, objective=objective, target=target, reduce=reduce)
        return float(score), float(reduced)
    if objective == "quantile":
        score = risk_score(predicted_frame, "quantile", quantile=quantile, reduce=reduce)
        return float(score), float(score)
    cvar = risk_score(predicted_frame, "cvar", alpha=alpha, reduce=reduce)
    return float(objective_score(cvar, "minimize", None)), float(cvar)


def _reported_point(scored: Any) -> float:
    """Second element of a ``(score, reported)`` pair, or the value itself."""
    if isinstance(scored, tuple) and len(scored) == 2:
        return float(scored[1])
    return float(scored)


def _score_path_frame(
    fit: Any,
    frame: pd.DataFrame,
    objective: str,
    reduce: str,
    target: Optional[float],
    quantile: Optional[float],
    alpha: Optional[float],
    external: Optional[Callable[..., Any]],
    drop_columns: Sequence[str],
) -> Tuple[float, float, Optional[pd.DataFrame]]:
    """Return ``(higher_is_better_score, reported_prediction, point_path)``.

    ``point_path`` is the per-step point prediction (one ``.pred`` column) of the
    frame that produced the score, so ``OptimizeResult.path_table`` reads the same
    numbers the search logged. It is ``None`` when a custom scorer returns only a
    number.
    """
    if external is not None:
        scored = external(frame)
        prediction = getattr(scored, "frame", None)
        if isinstance(prediction, pd.DataFrame):
            score, reported = _score_prediction_frame(
                prediction, objective, reduce, target, quantile, alpha
            )
            return score, reported, point_frame(prediction)
        reported = _reported_point(scored)
        if objective in ("maximize", "minimize", "target"):
            return float(objective_score(reported, objective, target)), reported, None
        raise ValueError(
            f"objective={objective!r} needs the prediction path from the scorer, "
            "including any interval or quantile columns. "
            "py_optimize does not invent those columns."
        )
    payload = frame.drop(columns=[column for column in drop_columns if column in frame.columns])
    prediction = prediction_path(fit.predict(payload))
    score, reported = _score_prediction_frame(
        prediction, objective, reduce, target, quantile, alpha
    )
    return score, reported, point_frame(prediction)


class _PathLog:
    """Scored horizon candidates, keyed by ``DecisionVar.path_label``."""

    def __init__(self, variables: Sequence[DecisionVar]) -> None:
        self.variables = list(variables)
        self.rows: List[Dict[str, Any]] = []
        self.frames: List[pd.DataFrame] = []
        self.points: List[Optional[pd.DataFrame]] = []
        self.errors: List[Tuple[Dict[str, Any], Exception]] = []

    def append(
        self,
        values: Dict[str, Any],
        frame: pd.DataFrame,
        predicted: float,
        score: float,
        viol: float,
        points: Optional[pd.DataFrame] = None,
    ) -> None:
        record: Dict[str, Any] = {
            "eval": len(self.rows),
            "feasible": bool(viol <= FEASIBLE_ATOL and np.isfinite(predicted)),
            "violation": float(viol),
            "predicted": float(predicted) if np.isfinite(predicted) else np.nan,
            "objective": float(score) if np.isfinite(score) else np.nan,
        }
        for var in self.variables:
            record[var.path_label] = values.get(var.path_label)
        self.rows.append(record)
        self.frames.append(frame.copy())
        self.points.append(None if points is None else points.copy())

    def frame(self) -> pd.DataFrame:
        if not self.rows:
            columns = ["eval", "feasible", "violation", "predicted", "objective"]
            columns.extend(var.path_label for var in self.variables)
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(self.rows)

    def best(self) -> Tuple[Dict[str, Any], bool]:
        """Return ``(record, used_infeasible)`` for the best evaluated path."""
        feasible = [row for row in self.rows if row["feasible"] and np.isfinite(row["objective"])]
        pool = feasible or [row for row in self.rows if np.isfinite(row.get("predicted", np.nan))]
        if not pool:
            raise RuntimeError(
                "optimize_path could not evaluate any candidate. "
                "Check that new_data contains every column predict() requires."
            )
        if feasible:
            pool.sort(key=lambda row: (-row["objective"], row["violation"], row["eval"]))
        else:
            pool.sort(key=lambda row: (row["violation"], -row["objective"], row["eval"]))
        return pool[0], not feasible


def _solve_path_lp(
    fit: Any,
    variables: Sequence[DecisionVar],
    template: pd.DataFrame,
    fixed: Optional[Dict[str, Any]],
    linear: Sequence[LinearConstraint],
    path_constraints: Sequence[Any],
    objective: str,
    reduced_at: Callable[[np.ndarray], float],
    drop_columns: Sequence[str],
) -> Tuple[Optional[np.ndarray], List[str]]:
    """Affine continuous path program. ``None`` means the heuristic should run.

    ``drop_columns`` is unused: ``reduced_at`` already drops them. It is kept
    so the call site reads like the scalar exact solver.
    """
    del drop_columns
    if not is_linear_reg(fit):
        return None, []
    blocked = [var for var in variables if var.kind != "continuous"]
    if blocked:
        labels = [var.path_label for var in blocked]
        kinds = sorted({var.kind for var in blocked})
        kind = kinds[0] if len(kinds) == 1 else kinds
        return None, [
            (
                f"Decision variable(s) {labels} are {kind}, so the horizon linear program "
                "does not apply. method='linprog' needs continuous bounds; method='auto' "
                "keeps the derivative-free search."
            )
        ]
    pinned = [var.path_label for var in variables if var.fixed]
    if pinned:
        return None, [
            (
                f"Decision variable(s) {pinned} have a single allowed value, so the exact "
                "linear program does not apply. Pass them in fixed= instead to keep the "
                "exact solver."
            )
        ]
    bounds = search_bounds(variables)
    if any(hi <= lo for lo, hi in bounds):
        return None, []
    left = np.array([lo + 0.25 * (hi - lo) for lo, hi in bounds], dtype=float)
    right = np.array([lo + 0.75 * (hi - lo) for lo, hi in bounds], dtype=float)
    try:
        first = _path_slopes(reduced_at, left, bounds)
        second = _path_slopes(reduced_at, right, bounds)
    except Exception:
        return None, []
    if first is None or second is None:
        return None, []
    for index, slope in enumerate(first):
        scale = max(1.0, abs(float(slope)), abs(float(second[index])))
        if abs(float(slope) - float(second[index])) > _SLOPE_ATOL + _SLOPE_RTOL * scale:
            return None, [_NOT_AFFINE]
    sign = -1.0 if objective == "maximize" else 1.0
    cost = sign * np.asarray(first, dtype=float)
    packed = _path_inequalities(variables, template, fixed, linear, path_constraints)
    if packed is False:
        return None, []
    a_ub, b_ub = packed
    try:
        result = linprog(cost, A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs")
    except Exception:
        return None, []
    if not getattr(result, "success", False) or result.x is None:
        if getattr(result, "status", None) == 2:
            return None, [INFEASIBLE_LP]
        return None, []
    return project_vector(np.asarray(result.x, dtype=float), variables), []


def _path_slopes(
    reduced_at: Callable[[np.ndarray], float],
    origin: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
) -> Optional[np.ndarray]:
    base = float(reduced_at(origin))
    if not np.isfinite(base):
        return None
    slopes = np.zeros(len(origin), dtype=float)
    for index, (lo, hi) in enumerate(bounds):
        step = max(1e-4, 0.05 * (float(hi) - float(lo)))
        trial = np.array(origin, dtype=float, copy=True)
        if trial[index] + step <= hi:
            trial[index] = trial[index] + step
        else:
            trial[index] = trial[index] - step
        delta = float(trial[index] - origin[index])
        if abs(delta) < 1e-12:
            return None
        shifted = float(reduced_at(trial))
        if not np.isfinite(shifted):
            return None
        slopes[index] = (shifted - base) / delta
    return slopes


def _path_inequalities(
    variables: Sequence[DecisionVar],
    template: pd.DataFrame,
    fixed: Optional[Dict[str, Any]],
    linear: Sequence[LinearConstraint],
    path_constraints: Sequence[Any],
) -> Any:
    """``A_ub @ x <= b_ub``, or False when a held column is missing."""
    size = len(variables)
    index_of: Dict[Tuple[str, int], int] = {}
    for index, var in enumerate(variables):
        step = 0 if var.step is None else int(var.step)
        index_of[(var.name, step)] = index
    rows: List[np.ndarray] = []
    limits: List[float] = []
    horizon = 1
    if index_of:
        horizon = max(step for _name, step in index_of) + 1
    for spec in path_constraints:
        if isinstance(spec, RampConstraint):
            steps = sorted(step for (name, step) in index_of if name == spec.column)
            for previous, current in zip(steps, steps[1:]):
                up = np.zeros(size)
                up[index_of[(spec.column, current)]] = 1.0
                up[index_of[(spec.column, previous)]] = -1.0
                down = -up
                rows.append(up)
                limits.append(float(spec.max_delta))
                rows.append(down)
                limits.append(float(spec.max_delta))
        elif isinstance(spec, CumulativeConstraint):
            coef = np.zeros(size)
            for (name, step), index in index_of.items():
                if name == spec.column:
                    coef[index] = 1.0
            if spec.ub is not None:
                rows.append(coef)
                limits.append(float(spec.ub))
            if spec.lb is not None:
                rows.append(-coef)
                limits.append(-float(spec.lb))
    for spec in linear:
        for step in range(horizon):
            coef = np.zeros(size)
            constant = 0.0
            for name, weight in spec.coef.items():
                key = (str(name), step)
                if key in index_of:
                    coef[index_of[key]] = float(weight)
                    continue
                held = _held_cell(template, fixed, step, str(name))
                if held is None:
                    return False
                constant += float(weight) * float(held)
            if spec.ub is not None:
                rows.append(coef.copy())
                limits.append(float(spec.ub) - constant)
            if spec.lb is not None:
                rows.append(-coef)
                limits.append(-float(spec.lb) + constant)
    if not rows:
        return None, None
    return np.vstack(rows), np.asarray(limits, dtype=float)


def _held_cell(
    template: pd.DataFrame,
    fixed: Optional[Dict[str, Any]],
    step: int,
    name: str,
) -> Optional[float]:
    if fixed and name in fixed:
        try:
            return float(fixed[name])
        except (TypeError, ValueError):
            return None
    if name not in template.columns:
        return None
    try:
        return float(template.iloc[step][name])
    except (TypeError, ValueError):
        return None
