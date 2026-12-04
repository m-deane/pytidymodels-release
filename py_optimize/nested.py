"""Share one budget across the groups of a nested fit.

``optimize_shared`` searches every group's copy of the levers in one joint
problem. A shared linear constraint sums the named columns across groups
(scalar group-sum only; a path across time is out of scope). The search
objective is the unweighted mean of the stored group predictions. That mean
mixes per-group units, so the reported top line follows the same rule as a
stacked nested ``optimize_inputs``: ``predicted``, ``baseline_predicted`` and
``improvement`` are NaN. Read ``by_group`` for each group's values. The shared
scalar the search maximised stays in ``history["predicted"]``. There is no
fairness, quota, or proportional-allocation term, so a steeper group may take
the whole budget.

The stored ``predict`` is called. The model is never refit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from scipy.optimize import linprog  # type: ignore[import-untyped]

from py_optimize.engines import refuse_non_scalar
from py_optimize.constraints import (
    LinearConstraint,
    assert_known_columns,
    parse_constraints,
    violation,
)
from py_optimize.linear_exact import INFEASIBLE_LP, _affine_slopes, is_linear_reg
from py_optimize.predict import (
    NO_SIGNS_WARNING,
    assert_decision_allowed,
    assert_not_time_series,
    baseline_row,
    bounds_range_warnings,
    is_nested,
    predict_row,
)
from py_optimize.result import OptimizeResult, empty_sign_check, python_scalar
from py_optimize.search import (
    EvaluationLog,
    criterion_met,
    improvement_of,
    objective_score,
    optimize_variables,
    require_count,
    require_seed,
)
from py_optimize.signs import build_sign_check, resolve_expected_signs
from py_optimize.space import DecisionVar, decode_vector, encode_row, parse_decision_vars

_METHODS = ("auto", "differential_evolution", "linprog", "milp")
_EXACT_METHODS = ("linprog", "milp")
_NOT_AFFINE = (
    "The fitted prediction is not affine in the decision variables, "
    "so method='auto' used the heuristic search."
)


@dataclass
class _Lever:
    """One group's copy of a decision column inside the joint search."""

    group: Any
    column: str
    spec: DecisionVar
    joint: DecisionVar


def optimize_shared(
    fit: Any,
    baseline: Any,
    decision_vars: Dict[str, Any],
    shared_constraints: Any,
    objective: str = "maximize",
    target: Optional[float] = None,
    constraints: Any = None,
    fixed: Optional[Dict[str, Any]] = None,
    method: str = "auto",
    n_starts: int = 8,
    max_evals: int = 200,
    seed: Optional[int] = None,
    expected_signs: Optional[Dict[str, Any]] = None,
) -> OptimizeResult:
    """Search nested groups under one shared budget without refitting.

    ``shared_constraints`` use the same linear dicts as ``optimize_inputs``.
    ``{"coef": {"spend": 1.0}, "ub": 10.0}`` caps the sum of ``spend`` across
    groups. Each candidate is scored as the unweighted mean of the group
    predictions, and that mean is logged in ``history["predicted"]``. The
    result's ``predicted``, ``baseline_predicted`` and ``improvement`` are NaN
    (``to_dict()`` reports ``None``), as on a stacked nested ``optimize_inputs``,
    because a mean of per-group outcomes mixes units. ``best_inputs`` maps each
    group to its column values, and ``by_group`` is the tidy per-group table
    with each group's own ``predicted``, ``baseline_predicted`` and
    ``improvement``.
    """
    n_starts_i, max_evals_i, seed_i = _validate_call(
        method, n_starts, max_evals, seed, objective, target
    )
    if not is_nested(fit):
        raise ValueError(
            "optimize_shared requires a nested fit with per-group models. "
            "Pass a fit from workflow().fit_nested(...)."
        )

    groups = list(fit.group_fits.keys())
    drop = [fit.group_col] if getattr(fit, "group_col", None) else []
    template = parse_decision_vars(decision_vars)
    names = [var.name for var in template]
    if fixed:
        overlap = sorted(set(fixed) & set(names))
        if overlap:
            raise ValueError(
                f"columns {overlap} are in both decision_vars and fixed; "
                "a column cannot be searched and held constant"
            )
    for key in groups:
        sub = fit.group_fits[key]
        assert_not_time_series(sub)
        assert_decision_allowed(sub, names)

    base = baseline_row(baseline)
    for column in drop:
        base.pop(column, None)
    shared_linear, shared_callables = parse_constraints(shared_constraints)
    if shared_callables:
        raise ValueError(
            "shared_constraints must be linear dicts "
            "{'coef': {...}, 'lb': ..., 'ub': ...}; callables are not a shared budget."
        )
    local_linear, local_callables = parse_constraints(constraints)
    known = list(base.keys()) + names + list((fixed or {}).keys())
    assert_known_columns(shared_linear, known)
    assert_known_columns(local_linear, known)

    levers = _expand_levers(groups, template)
    joint_vars = [lever.joint for lever in levers]
    joint_linear = _joint_linear(shared_linear, local_linear, levers, len(groups), names)
    joint_callables = _joint_callables(local_callables, levers, base, fixed, drop)
    start = decode_vector(encode_row(base, template), template)
    search_base = _search_baseline(base, fixed, levers, start)

    warnings: List[str] = []
    sign_maps = [resolve_expected_signs(fit.group_fits[key], expected_signs) for key in groups]
    if not any(sign_maps):
        warnings.append(NO_SIGNS_WARNING)
    for key in groups:
        warnings.extend(bounds_range_warnings(fit.group_fits[key], template, label=key))

    def score_assignment(
        assignment: Dict[Any, Dict[str, Any]],
    ) -> Tuple[float, float, Dict[Any, float]]:
        return _score_assignment(fit, groups, assignment, base, fixed, drop, objective, target)

    solved, exact_method, exact_warnings = _try_exact(
        fit,
        groups,
        base,
        template,
        levers,
        joint_linear,
        joint_callables,
        objective,
        fixed,
        drop,
        method,
        search_base,
    )
    if (
        solved is not None
        and method in _EXACT_METHODS
        and not _exact_method_ok(method, exact_method)
    ):
        raise ValueError(
            f"method={method!r} does not apply to this problem "
            f"(the exact solver would use {exact_method!r})."
        )
    if solved is not None:
        log = EvaluationLog(joint_vars)
        _append_assignment(
            log,
            levers,
            search_base,
            _baseline_groups(groups, start),
            score_assignment,
            joint_linear,
            joint_callables,
        )
        _append_assignment(
            log, levers, search_base, solved, score_assignment, joint_linear, joint_callables
        )
        record, used_infeasible = log.best()
        if used_infeasible and method in _EXACT_METHODS:
            raise ValueError(f"method={method!r} returned a row that violates a constraint")
        if not used_infeasible:
            return _assemble(
                groups,
                names,
                template,
                start,
                _assignment_from_record(levers, record),
                score_assignment,
                log,
                exact_method,
                True,
                warnings,
                sign_maps,
                objective,
                target,
                used_infeasible=False,
            )
        # Auto falls through when the exact point is infeasible.
        solved = None

    if method in _EXACT_METHODS and solved is None:
        detail = "; ".join(exact_warnings) or (
            "it needs nested linear_reg fits, objective 'minimize' or 'maximize', "
            "continuous decision variables, no callable constraints, and a prediction "
            "that is affine in the decision variables"
        )
        raise ValueError(f"method={method!r} does not apply: {detail}")
    if method == "auto" and exact_warnings:
        warnings.extend(exact_warnings)
    elif (
        method == "auto"
        and objective in ("maximize", "minimize")
        and not joint_callables
        and all(is_linear_reg(fit.group_fits[key]) for key in groups)
        and all(lever.spec.kind == "continuous" for lever in levers)
    ):
        warnings.append(_NOT_AFFINE)

    log, search_method, solver_success, de_warnings = optimize_variables(
        fit.group_fits[groups[0]],
        search_base,
        joint_vars,
        joint_linear,
        joint_callables,
        objective,
        target,
        None,
        n_starts_i,
        max_evals_i,
        seed_i,
        drop,
        score_fn=_joint_score_fn(levers, score_assignment),
    )
    warnings.extend(de_warnings)
    record, used_infeasible = log.best()
    finite = search_method in ("enumeration", "monotone_bound", "linprog", "milp")
    return _assemble(
        groups,
        names,
        template,
        start,
        _assignment_from_record(levers, record),
        score_assignment,
        log,
        search_method,
        bool((not used_infeasible) and (solver_success or finite)),
        warnings,
        sign_maps,
        objective,
        target,
        used_infeasible=used_infeasible,
    )


def _exact_method_ok(requested: str, solved_method: str) -> bool:
    """True when an explicit exact method matches what the solver used."""
    if requested == solved_method:
        return True
    # A category-free model with every lever pinned is scored by enumeration.
    return requested == "linprog" and solved_method == "enumeration"


def _baseline_groups(groups: Sequence[Any], start: Dict[str, Any]) -> Dict[Any, Dict[str, Any]]:
    """Copy one projected baseline across groups."""
    return {group: dict(start) for group in groups}


def _validate_call(
    method: str,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    objective: str,
    target: Optional[float],
) -> Tuple[int, int, Optional[int]]:
    refuse_non_scalar(method)
    if method not in _METHODS:
        raise ValueError(
            f"method must be one of {_METHODS}, got {method!r}. "
            "method='auto' selects linprog when every group prediction "
            "is affine in the decision variables."
        )
    n_starts_i = require_count("n_starts", n_starts)
    max_evals_i = require_count("max_evals", max_evals)
    seed_i = require_seed(seed)
    objective_score(0.0, objective, target)
    return n_starts_i, max_evals_i, seed_i


def _expand_levers(groups: Sequence[Any], template: Sequence[DecisionVar]) -> List[_Lever]:
    levers: List[_Lever] = []
    for group_index, group in enumerate(groups):
        for spec in template:
            label = f"{spec.name}[{group_index}:{group}]"
            levers.append(
                _Lever(
                    group=group,
                    column=spec.name,
                    spec=spec,
                    joint=replace(spec, name=label),
                )
            )
    return levers


def _search_baseline(
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
    levers: Sequence[_Lever],
    start: Dict[str, Any],
) -> Dict[str, Any]:
    row = dict(base)
    if fixed:
        row.update(fixed)
    for lever in levers:
        row[lever.joint.name] = start[lever.column]
    return row


def _joint_linear(
    shared: Sequence[LinearConstraint],
    local: Sequence[LinearConstraint],
    levers: Sequence[_Lever],
    n_groups: int,
    names: Sequence[str],
) -> List[LinearConstraint]:
    """Rewrite per-group and shared specs onto the joint column names."""
    decision_names = set(names)
    out: List[LinearConstraint] = []
    for spec in shared:
        coef: Dict[str, float] = {}
        for lever in levers:
            if lever.column in spec.coef:
                coef[lever.joint.name] = float(spec.coef[lever.column])
        for name, weight in spec.coef.items():
            if name not in decision_names:
                # The column is held once on the row and counted once per group.
                coef[name] = float(weight) * float(n_groups)
        out.append(LinearConstraint(coef=coef, lb=spec.lb, ub=spec.ub))
    for spec in local:
        groups = []
        for lever in levers:
            if lever.group not in groups:
                groups.append(lever.group)
        for group in groups:
            coef = {}
            for name, weight in spec.coef.items():
                match = _find_lever(levers, group, name)
                if match is None:
                    coef[name] = float(weight)
                else:
                    coef[match.joint.name] = float(weight)
            out.append(LinearConstraint(coef=coef, lb=spec.lb, ub=spec.ub))
    return out


def _find_lever(levers: Sequence[_Lever], group: Any, column: str) -> Optional[_Lever]:
    for lever in levers:
        if lever.group == group and lever.column == column:
            return lever
    return None


def _joint_callables(
    callables: Sequence[Callable[..., Any]],
    levers: Sequence[_Lever],
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
    drop: Sequence[str],
) -> List[Callable[[Dict[str, Any]], float]]:
    """Apply each per-group callable to that group's own columns."""
    groups: List[Any] = []
    for lever in levers:
        if lever.group not in groups:
            groups.append(lever.group)
    wrapped: List[Callable[[Dict[str, Any]], float]] = []
    for fn in callables:
        for group in groups:
            wrapped.append(_bind_callable(fn, group, levers, base, fixed, drop))
    return wrapped


def _bind_callable(
    fn: Callable[..., Any],
    group: Any,
    levers: Sequence[_Lever],
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
    drop: Sequence[str],
) -> Callable[[Dict[str, Any]], float]:
    def wrapped(row: Dict[str, Any]) -> float:
        local = _group_feature_row(group, _assignment_from_row(levers, row), base, fixed, drop)
        return float(fn(local))

    return wrapped


def _assignment_from_row(
    levers: Sequence[_Lever], row: Dict[str, Any]
) -> Dict[Any, Dict[str, Any]]:
    assignment: Dict[Any, Dict[str, Any]] = {}
    for lever in levers:
        assignment.setdefault(lever.group, {})[lever.column] = row[lever.joint.name]
    return assignment


def _assignment_from_record(
    levers: Sequence[_Lever], record: Dict[str, Any]
) -> Dict[Any, Dict[str, Any]]:
    assignment: Dict[Any, Dict[str, Any]] = {}
    for lever in levers:
        assignment.setdefault(lever.group, {})[lever.column] = record[lever.joint.name]
    return assignment


def _group_feature_row(
    group: Any,
    assignment: Dict[Any, Dict[str, Any]],
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
    drop: Sequence[str],
) -> Dict[str, Any]:
    row = dict(base)
    for column in drop:
        row.pop(column, None)
    row.update(assignment.get(group, {}))
    if fixed:
        row.update(fixed)
    return row


def _score_assignment(
    fit: Any,
    groups: Sequence[Any],
    assignment: Dict[Any, Dict[str, Any]],
    base: Dict[str, Any],
    fixed: Optional[Dict[str, Any]],
    drop: Sequence[str],
    objective: str,
    target: Optional[float],
) -> Tuple[float, float, Dict[Any, float]]:
    """Unweighted mean of stored group predictions. Higher score is better."""
    per_group: Dict[Any, float] = {}
    for group in groups:
        row = _group_feature_row(group, assignment, base, fixed, drop)
        per_group[group] = predict_row(fit.group_fits[group], row, drop_columns=drop)
    predicted = float(np.mean([per_group[group] for group in groups]))
    return objective_score(predicted, objective, target), predicted, per_group


def _joint_score_fn(
    levers: Sequence[_Lever],
    score_assignment: Callable[[Dict[Any, Dict[str, Any]]], Tuple[float, float, Dict[Any, float]]],
) -> Callable[[Dict[str, Any]], Tuple[float, float]]:
    def score_fn(row: Dict[str, Any]) -> Tuple[float, float]:
        score, predicted, _per_group = score_assignment(_assignment_from_row(levers, row))
        return score, predicted

    return score_fn


def _append_assignment(
    log: EvaluationLog,
    levers: Sequence[_Lever],
    search_base: Dict[str, Any],
    assignment: Dict[Any, Dict[str, Any]],
    score_assignment: Callable[[Dict[Any, Dict[str, Any]]], Tuple[float, float, Dict[Any, float]]],
    linear: Sequence[LinearConstraint],
    callables: Sequence[Any],
) -> None:
    row = dict(search_base)
    values: Dict[str, Any] = {}
    for lever in levers:
        value = assignment[lever.group][lever.column]
        row[lever.joint.name] = value
        values[lever.joint.name] = value
    score, predicted, _per_group = score_assignment(assignment)
    viol = violation(row, linear, callables)
    log.append(values, predicted, score, viol)


def _try_exact(
    fit: Any,
    groups: Sequence[Any],
    base: Dict[str, Any],
    template: Sequence[DecisionVar],
    levers: Sequence[_Lever],
    joint_linear: Sequence[LinearConstraint],
    joint_callables: Sequence[Any],
    objective: str,
    fixed: Optional[Dict[str, Any]],
    drop: Sequence[str],
    method: str,
    search_base: Dict[str, Any],
) -> Tuple[Optional[Dict[Any, Dict[str, Any]]], str, List[str]]:
    """Linear program on the stacked mean. None means the heuristic should run."""
    if method not in ("auto",) + _EXACT_METHODS:
        return None, "", []
    if objective not in ("maximize", "minimize"):
        return None, "", []
    if joint_callables:
        return None, "", []
    if any(lever.spec.kind != "continuous" for lever in levers):
        return None, "", []
    if any(not is_linear_reg(fit.group_fits[group]) for group in groups):
        return None, "", []

    free_template = [var for var in template if not var.fixed]
    slopes: Dict[Any, Dict[str, float]] = {}
    for group in groups:
        found = _affine_slopes(fit.group_fits[group], base, free_template, fixed, drop)
        if found is None:
            return None, "", []
        slopes[group] = found

    free = [lever for lever in levers if not lever.spec.fixed]
    names = [lever.joint.name for lever in free]
    n_groups = float(len(groups))
    sign = -1.0 if objective == "maximize" else 1.0
    costs: List[float] = []
    bounds: List[Tuple[float, float]] = []
    for lever in free:
        pair = _numeric_bounds(lever.spec)
        if pair is None:
            return None, "", []
        costs.append(sign * float(slopes[lever.group][lever.column]) / n_groups)
        bounds.append(pair)
    if not free:
        pinned: Dict[Any, Dict[str, Any]] = {}
        for lever in levers:
            pair = _numeric_bounds(lever.spec)
            if pair is None:
                return None, "", []
            pinned.setdefault(lever.group, {})[lever.column] = pair[0]
        return pinned, "enumeration", []
    matrix, limits = _inequalities(joint_linear, names, search_base)
    if joint_linear and matrix is None:
        return None, "", []
    if matrix is not None and matrix.size == 0:
        matrix, limits = None, None
    try:
        result = linprog(
            np.asarray(costs, dtype=float),
            A_ub=matrix,
            b_ub=limits,
            bounds=bounds,
            method="highs",
        )
    except Exception:
        return None, "", []
    if not getattr(result, "success", False) or result.x is None:
        if getattr(result, "status", None) == 2:
            return None, "", [INFEASIBLE_LP]
        return None, "", []

    assignment: Dict[Any, Dict[str, Any]] = {}
    cursor = 0
    for lever in levers:
        pair = _numeric_bounds(lever.spec)
        if pair is None:
            return None, "", []
        low, high = pair
        if lever.spec.fixed:
            value: Any = low
        else:
            raw = float(result.x[cursor])
            value = float(np.clip(raw, low, high))
            cursor += 1
        assignment.setdefault(lever.group, {})[lever.column] = value
    return assignment, "linprog", []


def _numeric_bounds(var: DecisionVar) -> Optional[Tuple[float, float]]:
    """Continuous bounds, or None when the spec is not a numeric box."""
    if var.low is None or var.high is None:
        return None
    return float(var.low), float(var.high)


def _inequalities(
    linear: Sequence[LinearConstraint],
    names: Sequence[str],
    search_base: Dict[str, Any],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """``A_ub @ x <= b_ub`` for free joint levers.

    Columns that are not free levers (a pinned lever or a baseline column)
    move to the right-hand side. ``(None, None)`` means a named column is
    missing, which is distinct from an empty inequality set.
    """
    rows: List[List[float]] = []
    limits: List[float] = []
    name_set = set(names)
    for spec in linear:
        coef = [float(spec.coef.get(name, 0.0)) for name in names]
        constant = 0.0
        for name, weight in spec.coef.items():
            if name in name_set:
                continue
            if name not in search_base:
                return None, None
            constant += float(weight) * float(search_base[name])
        if spec.ub is not None:
            rows.append(coef)
            limits.append(float(spec.ub) - constant)
        if spec.lb is not None:
            rows.append([-value for value in coef])
            limits.append(-(float(spec.lb) - constant))
    if not rows:
        return np.zeros((0, len(names))), np.zeros((0,))
    return np.asarray(rows, dtype=float), np.asarray(limits, dtype=float)


def _assemble(
    groups: Sequence[Any],
    names: Sequence[str],
    template: Sequence[DecisionVar],
    start: Dict[str, Any],
    assignment: Dict[Any, Dict[str, Any]],
    score_assignment: Callable[[Dict[Any, Dict[str, Any]]], Tuple[float, float, Dict[Any, float]]],
    log: EvaluationLog,
    method: str,
    converged: bool,
    warnings: List[str],
    sign_maps: Sequence[Optional[Dict[str, int]]],
    objective: str,
    target: Optional[float],
    used_infeasible: bool,
) -> OptimizeResult:
    baseline_assignment = _baseline_groups(groups, start)
    try:
        base_preds = score_assignment(baseline_assignment)[2]
        best_preds = score_assignment(assignment)[2]
    except Exception as exc:
        raise ValueError(
            "predict() failed on the baseline row. baseline must include every "
            "column the fitted formula or recipe requires, other than decision_vars."
        ) from exc

    rows: List[Dict[str, Any]] = []
    best_inputs: Dict[Any, Dict[str, Any]] = {}
    sign_frames = []
    for index, group in enumerate(groups):
        chosen = {name: python_scalar(assignment[group][name]) for name in names}
        best_inputs[group] = chosen
        predicted = float(best_preds[group])
        baseline_predicted = float(base_preds[group])
        improvement = improvement_of(predicted, baseline_predicted, objective, target)
        for name in names:
            rows.append(
                {
                    "group": group,
                    "variable": name,
                    "value": chosen[name],
                    "predicted": predicted,
                    "baseline_predicted": baseline_predicted,
                    "improvement": improvement,
                }
            )
        frame = build_sign_check(
            template,
            {name: python_scalar(start[name]) for name in names},
            chosen,
            sign_maps[index],
        )
        if len(frame):
            tagged = frame.copy()
            tagged.insert(0, "group", group)
            sign_frames.append(tagged)

    out_warnings = list(warnings)
    if used_infeasible:
        out_warnings.append(
            "No feasible candidate was evaluated; the returned row is the least "
            "violating point and converged is False."
        )
    # The shared mean drives the search and the convergence test, but it mixes
    # per-group units, so the top line is NaN as on a stacked optimize_inputs.
    mean_predicted = float(np.mean([best_preds[group] for group in groups]))
    out_warnings.append(
        "predicted, baseline_predicted and improvement are NaN on a shared-budget "
        "result, because a mean of per-group outcomes mixes units. Read by_group "
        "for each group's values; the shared mean the search maximised is "
        "history['predicted']."
    )
    return OptimizeResult(
        best_inputs=best_inputs,
        predicted=float("nan"),
        baseline_predicted=float("nan"),
        improvement=float("nan"),
        history=log.frame(),
        n_evals=len(log.rows),
        solver_success=bool(converged) and not used_infeasible,
        converged=bool(
            not used_infeasible
            and criterion_met(objective, mean_predicted, target, bool(converged))
        ),
        method=method,
        warnings=out_warnings,
        sign_check=pd.concat(sign_frames, ignore_index=True) if sign_frames else empty_sign_check(),
        by_group=pd.DataFrame(rows),
        baseline_inputs={
            group: {name: python_scalar(start[name]) for name in names} for group in groups
        },
    )
