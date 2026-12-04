"""Derivative-free search over a decoded candidate row."""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import differential_evolution, minimize

from py_optimize.constraints import ConstraintFn, LinearConstraint, violation
from py_optimize.predict import predict_row
from py_optimize.space import (
    DecisionVar,
    decode_vector,
    encode_row,
    project_vector,
    search_bounds,
)

# Above this Cartesian product, categories are integer-encoded inside DE.
CATEGORICAL_ENUM_CAP = 32

# Feasibility tolerance on the summed positive violation.
FEASIBLE_ATOL = 1e-7

# A ``target`` run is met when the prediction is within this relative distance
# of the target (absolute below a target of 1).
TARGET_TOLERANCE = 1e-6


def require_count(name: str, value: Any) -> int:
    """Integer ``>= 1``. Rejects bools and values that are not already whole."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    try:
        number = int(value)
        whole = number == value
    except (TypeError, ValueError):
        whole = False
        number = 0
    if not whole or number < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return number


def require_seed(seed: Any) -> int | None:
    """``None`` or an integer seed. ``True`` is not a seed."""
    if seed is None:
        return None
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an int or None, got {seed!r}")
    return int(seed)


Evaluator = Callable[[np.ndarray], float]

# ``score_fn(row) -> (score, reported_prediction)``. Higher score is better.
# When it is set, the evaluator does not call the primary fit's ``predict()``.
ScoreFn = Callable[[Dict[str, Any]], Tuple[float, float]]


def objective_score(predicted: float, objective: str, target: Optional[float]) -> float:
    """Higher is better, for every objective string."""
    if objective == "maximize":
        return float(predicted)
    if objective == "minimize":
        return -float(predicted)
    if objective == "target":
        if target is None:
            raise ValueError("objective='target' requires target=")
        return -abs(float(predicted) - float(target))
    raise ValueError(
        "objective must be 'maximize', 'minimize', or 'target', got " + repr(objective)
    )


def criterion_met(
    objective: str,
    predicted: float,
    target: Optional[float],
    solver_success: bool,
) -> bool:
    """True when the run met its objective, not merely when the solver stopped cleanly.

    ``objective="target"`` is met when the prediction is within
    ``TARGET_TOLERANCE`` of the target. Every other objective has no
    finish line short of the optimum, so the solver's own success flag stands.
    """
    if objective == "target" and target is not None:
        scale = max(1.0, abs(float(target)))
        return bool(abs(float(predicted) - float(target)) <= TARGET_TOLERANCE * scale)
    return bool(solver_success)


def improvement_of(
    predicted: float,
    baseline_predicted: float,
    objective: str,
    target: Optional[float],
) -> float:
    """Objective gain versus the baseline. Higher is better."""
    if objective == "maximize":
        return float(predicted - baseline_predicted)
    if objective == "minimize":
        return float(baseline_predicted - predicted)
    if target is None:
        raise ValueError("objective='target' requires target=")
    return abs(float(baseline_predicted) - float(target)) - abs(float(predicted) - float(target))


# ``.pred_quantile_0.1`` (level 0.1) or ``.pred_q0.1`` / ``.pred_q10`` (percent).
_QUANTILE_COLUMN = re.compile(
    r"^\.(?:pred_quantile_(?P<prob>[0-9]*\.?[0-9]+)|pred_q(?P<token>[0-9]*\.?[0-9]+))$"
)
_INTERVAL_COLUMNS = (".pred_lower", ".pred_upper", ".conf_lo", ".conf_hi")
_REDUCERS = ("sum", "mean", "last")


def _unit_interval(name: str, value: Any) -> float:
    """Return ``value`` when it lies in ``(0, 1]``."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}") from exc
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return number


def _parse_quantile_level(name: str) -> Optional[float]:
    """Parse a quantile level from a prediction column name, or return None."""
    match = _QUANTILE_COLUMN.match(str(name))
    if match is None:
        return None
    probability = match.group("prob")
    if probability is not None:
        level = float(probability)
        if 0.0 < level <= 1.0:
            return level
        return None
    token_text = match.group("token")
    if token_text is None:
        return None
    token = float(token_text)
    if 0.0 < token <= 1.0:
        return token
    if 1.0 < token <= 100.0:
        return token / 100.0
    return None


def _as_point_path(predicted: Any) -> np.ndarray:
    """Point predictions along a horizon. A frame contributes only ``.pred``."""
    if isinstance(predicted, pd.DataFrame):
        if ".pred" not in predicted.columns:
            raise ValueError("horizon_score requires a '.pred' column on a DataFrame path")
        values = predicted[".pred"].to_numpy(dtype=float)
    elif isinstance(predicted, pd.Series):
        values = predicted.to_numpy(dtype=float)
    else:
        values = np.asarray(predicted, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("horizon path must contain at least one prediction")
    if not np.isfinite(values).all():
        raise ValueError("horizon path contains a non-finite prediction")
    return cast(np.ndarray, np.asarray(values, dtype=float))


def horizon_score(
    predicted: Any,
    objective: str = "maximize",
    target: Optional[float] = None,
    reduce: str = "sum",
) -> float:
    """Reduce a path, then score it with :func:`objective_score`.

    ``reduce`` is ``sum``, ``mean``, or ``last``. Under ``maximize`` the
    result is that hand total. ``minimize`` and ``target`` wrap the reduced
    number, so higher is still better. Scalar ``objective_score`` is unchanged.
    """
    if reduce not in _REDUCERS:
        raise ValueError("reduce must be 'sum', 'mean', or 'last', got " + repr(reduce))
    values = _as_point_path(predicted)
    if reduce == "sum":
        reduced = float(np.sum(values))
    elif reduce == "mean":
        reduced = float(np.mean(values))
    else:
        reduced = float(values[-1])
    return objective_score(reduced, objective, target)


def _mean_finite(values: np.ndarray, label: str) -> float:
    flat = np.asarray(values, dtype=float).ravel()
    if flat.size == 0 or not np.isfinite(flat).all():
        raise ValueError(f"objective='cvar' {label} contains no finite values")
    return float(np.mean(flat))


def _lower_bound_column(frame: pd.DataFrame) -> Optional[str]:
    if ".pred_lower" in frame.columns:
        return ".pred_lower"
    if ".conf_lo" in frame.columns:
        return ".conf_lo"
    return None


def _distributional_cvar(frame: pd.DataFrame, alpha: float) -> Optional[float]:
    """Mean of quantile columns at or below ``alpha``, or None if there are none.

    Quantile columns that are all above ``alpha`` raise. Interval columns are
    not a fallback while any quantile column is present.
    """
    parsed: List[Tuple[float, str]] = []
    for column in frame.columns:
        level = _parse_quantile_level(str(column))
        if level is not None:
            parsed.append((level, str(column)))
    if not parsed:
        return None
    chosen: List[str] = []
    seen = set()
    for level, column in sorted(parsed, key=lambda item: (item[0], item[1])):
        if level > alpha + 1e-12:
            continue
        key = round(level, 9)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(column)
    if not chosen:
        raise ValueError(
            "objective='cvar' found quantile columns but none with level <= "
            f"alpha={alpha}. Supply a lower-tail quantile prediction; "
            "py_optimize does not invent one and does not fall back to intervals "
            "while quantile columns are present."
        )
    values = frame.loc[:, chosen].to_numpy(dtype=float)
    return _mean_finite(values, "quantile CVaR")


def _point_cvar(point: np.ndarray, alpha: float) -> float:
    """Mean of the lowest ``max(1, ceil(alpha * H))`` point predictions."""
    if point.size == 0:
        raise ValueError("objective='cvar' requires at least one point on the path")
    if not np.isfinite(point).all():
        raise ValueError("objective='cvar' point path contains a non-finite prediction")
    horizon = int(point.size)
    tail = max(1, math.ceil(alpha * horizon - 1e-12))
    tail = min(tail, horizon)
    return float(np.mean(np.sort(point)[:tail]))


def risk_score(
    frame: pd.DataFrame,
    objective: str,
    quantile: Optional[float] = None,
    alpha: Optional[float] = None,
    reduce: str = "mean",
) -> float:
    """Score a prediction path for ``quantile`` or ``cvar``.

    ``quantile`` requires a matching quantile column. The score is
    :func:`horizon_score` of that column under ``maximize`` and ``reduce``
    (default ``mean``). A missing column raises ``ValueError``.

    ``cvar`` requires ``alpha`` in ``(0, 1]`` and returns the lower-tail CVaR
    itself. A higher-is-better search score is
    ``objective_score(cvar, "minimize")``. Quantile columns whose levels are
    ``<= alpha`` are averaged over the path when any quantile column exists.
    Otherwise the mean of ``.pred_lower`` or ``.conf_lo`` is used. With neither
    quantile nor interval columns, CVaR is the mean of the lowest
    ``max(1, ceil(alpha * H))`` ``.pred`` values. Omitting ``alpha`` raises;
    ``cvar`` is not treated as maximize.

    Yardstick ``pinball_loss`` and ``weighted_interval_score`` are not
    reimplemented here.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("risk_score requires a prediction DataFrame")
    if objective == "quantile":
        if quantile is None:
            raise ValueError("objective='quantile' requires quantile=")
        level = _unit_interval("quantile", quantile)
        column = _matching_quantile_column(frame, level)
        return horizon_score(frame[column], objective="maximize", reduce=reduce)
    if objective == "cvar":
        if alpha is None:
            raise ValueError(
                "objective='cvar' requires alpha= in (0, 1] and a prediction path. "
                "It is not treated as maximize."
            )
        level = _unit_interval("alpha", alpha)
        distributional = _distributional_cvar(frame, level)
        if distributional is not None:
            return distributional
        lower = _lower_bound_column(frame)
        if lower is not None:
            return _mean_finite(frame[lower].to_numpy(dtype=float), "interval CVaR")
        if any(name in frame.columns for name in _INTERVAL_COLUMNS):
            raise ValueError(
                "objective='cvar' found a prediction interval but no lower bound "
                "('.pred_lower' or '.conf_lo'). py_optimize does not invent one."
            )
        if ".pred" not in frame.columns:
            raise ValueError(
                "objective='cvar' requires a '.pred' column when no quantile or "
                "interval columns are present"
            )
        return _point_cvar(frame[".pred"].to_numpy(dtype=float), level)
    raise ValueError("objective must be 'quantile' or 'cvar', got " + repr(objective))


def _matching_quantile_column(frame: pd.DataFrame, quantile: float) -> str:
    matches: List[Tuple[float, str]] = []
    for column in frame.columns:
        level = _parse_quantile_level(str(column))
        if level is not None and math.isclose(level, quantile, rel_tol=0.0, abs_tol=1e-9):
            matches.append((abs(level - quantile), str(column)))
    if not matches:
        raise ValueError(
            f"objective='quantile' requires a column for quantile={quantile:g}. "
            "Supply quantile predictions (for example '.pred_quantile_"
            f"{quantile:g}'); py_optimize does not invent them."
        )
    matches.sort(key=lambda item: (item[0], item[1]))
    return matches[0][1]


class EvaluationLog:
    """Every ``predict()`` call made during a search."""

    def __init__(self, variables: Sequence[DecisionVar]) -> None:
        self.variables = list(variables)
        self.rows: List[Dict[str, Any]] = []
        # ``(values, exception)`` for each candidate ``predict()`` could not score.
        self.errors: List[Tuple[Dict[str, Any], Exception]] = []

    def append(
        self,
        values: Dict[str, Any],
        predicted: float,
        score: float,
        viol: float,
    ) -> None:
        record: Dict[str, Any] = {
            "eval": len(self.rows),
            "feasible": bool(viol <= FEASIBLE_ATOL and np.isfinite(predicted)),
            "violation": float(viol),
            "predicted": float(predicted) if np.isfinite(predicted) else np.nan,
            "objective": float(score) if np.isfinite(score) else np.nan,
        }
        for var in self.variables:
            record[var.name] = values.get(var.name)
        self.rows.append(record)

    def frame(self) -> pd.DataFrame:
        if not self.rows:
            columns = ["eval", "feasible", "violation", "predicted", "objective"]
            columns.extend(var.name for var in self.variables)
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(self.rows)

    def best(self) -> Tuple[Dict[str, Any], bool]:
        """Return ``(record, used_infeasible)`` for the best evaluated row."""
        feasible = [row for row in self.rows if row["feasible"] and np.isfinite(row["objective"])]
        pool = feasible or [row for row in self.rows if np.isfinite(row.get("predicted", np.nan))]
        if not pool:
            raise RuntimeError(
                "optimize_inputs could not evaluate any candidate. "
                "Check that baseline contains every column predict() requires."
            )
        if feasible:
            pool.sort(key=lambda row: (-row["objective"], row["violation"], row["eval"]))
        else:
            # With no feasible row, return the least violating point.
            pool.sort(key=lambda row: (row["violation"], -row["objective"], row["eval"]))
        return pool[0], not feasible


def _scipy_at_least(major: int, minor: int) -> bool:
    parts = scipy.__version__.split(".")
    numbers = []
    for part in parts[:2]:
        digits = "".join(ch for ch in part if ch.isdigit())
        numbers.append(int(digits) if digits else 0)
    while len(numbers) < 2:
        numbers.append(0)
    return (numbers[0], numbers[1]) >= (major, minor)


def make_evaluator(
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
    log: EvaluationLog,
    score_fn: Optional[ScoreFn] = None,
) -> Evaluator:
    """Build the scalar function differential evolution minimises."""

    def evaluate(vector: np.ndarray) -> float:
        projected = project_vector(np.asarray(vector, dtype=float), variables)
        values = decode_vector(projected, variables)
        row = dict(baseline)
        row.update(values)
        if fixed:
            row.update(fixed)
            values = dict(values)
            for key, val in fixed.items():
                if key in {var.name for var in variables}:
                    values[key] = val
        viol = violation(row, linear, callables)
        try:
            if score_fn is None:
                predicted = predict_row(fit, row, drop_columns=drop_columns)
                score = objective_score(predicted, objective, target)
            else:
                score, predicted = score_fn(row)
                score = float(score)
                predicted = float(predicted)
        except Exception as exc:
            log.errors.append((dict(values), exc))
            log.append(values, np.nan, -np.inf, viol + 1.0)
            return 1e12 + float(viol)
        log.append(values, predicted, score, viol)
        # Large penalty keeps infeasible rows from winning the inner search.
        return float(-score + 1e6 * viol)

    return evaluate


def _polish(
    evaluate: Evaluator,
    x0: np.ndarray,
    variables: Sequence[DecisionVar],
    bounds: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """L-BFGS-B on continuous coordinates, then Nelder-Mead if that fails."""
    continuous = [i for i, var in enumerate(variables) if var.kind == "continuous"]
    anchored = project_vector(x0, variables)
    if not continuous:
        return anchored

    def continuous_objective(free: np.ndarray) -> float:
        full = anchored.copy()
        full[continuous] = free
        return evaluate(full)

    free0 = anchored[continuous]
    free_bounds = [bounds[i] for i in continuous]
    polished = anchored.copy()
    try:
        result = minimize(
            continuous_objective,
            free0,
            method="L-BFGS-B",
            bounds=free_bounds,
            options={"maxfun": max(40, 20 * len(continuous)), "ftol": 1e-12},
        )
        polished[continuous] = np.asarray(result.x, dtype=float)
        polished = project_vector(polished, variables)
    except Exception:
        polished = anchored
    try:
        nelder = minimize(
            continuous_objective,
            polished[continuous],
            method="Nelder-Mead",
            options={"maxfev": max(40, 20 * len(continuous)), "xatol": 1e-8, "fatol": 1e-12},
        )
        candidate = anchored.copy()
        candidate[continuous] = np.asarray(nelder.x, dtype=float)
        candidate = project_vector(candidate, variables)
        if evaluate(candidate) <= evaluate(polished):
            polished = candidate
    except Exception:
        pass
    return project_vector(polished, variables)


def _run_de(
    evaluate: Evaluator,
    variables: Sequence[DecisionVar],
    x_baseline: np.ndarray,
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
) -> Tuple[np.ndarray, bool, List[str]]:
    """Differential evolution plus a local polish. Returns ``(x, success, warnings)``."""
    warnings: List[str] = []
    bounds = search_bounds(variables)
    ndim = len(variables)
    popsize = max(1, int(n_starts))
    maxiter = max(1, int(max_evals) // (popsize * ndim) - 1)
    integrality = np.array([0 if var.kind == "continuous" else 1 for var in variables], dtype=int)
    kwargs: Dict[str, Any] = {
        "func": evaluate,
        "bounds": bounds,
        "maxiter": maxiter,
        "popsize": popsize,
        "polish": False,
        "workers": 1,
        "updating": "immediate",
        "atol": 0.0,
        "tol": 1e-8,
        "mutation": (0.5, 1.0),
        "recombination": 0.7,
        "init": "latinhypercube",
    }
    if seed is not None:
        kwargs["seed"] = int(seed)
    if int(integrality.sum()) and _scipy_at_least(1, 9):
        kwargs["integrality"] = integrality
    elif int(integrality.sum()):
        warnings.append(
            "SciPy is older than 1.9, so integer decisions are rounded after each "
            "evaluation instead of using differential_evolution(integrality=...)."
        )

    try:
        result = differential_evolution(**kwargs)
    except TypeError:
        kwargs.pop("integrality", None)
        kwargs.pop("updating", None)
        result = differential_evolution(**kwargs)

    start = project_vector(np.asarray(result.x, dtype=float), variables)
    # Keep the baseline in the race even if the population missed it.
    evaluate(x_baseline)
    polished = _polish(evaluate, start, variables, bounds)
    evaluate(polished)
    return polished, bool(getattr(result, "success", False)), warnings


def _enumerable_levels(var: DecisionVar) -> Optional[List[Any]]:
    """Levels to enumerate, or None when the variable must stay inside DE.

    Integer ranges wider than the enumeration cap stay in the evolution so a
    ``0..10_000`` lever does not become a grid.
    """
    if var.fixed:
        return None
    if var.kind == "categorical":
        return list(var.levels or [])
    if var.kind == "integer":
        width = int(var.high) - int(var.low) + 1
        if 0 < width <= CATEGORICAL_ENUM_CAP:
            return list(range(int(var.low), int(var.high) + 1))
    return None


def optimize_variables(
    fit: Any,
    baseline: Dict[str, Any],
    variables: Sequence[DecisionVar],
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    drop_columns: Sequence[str],
    score_fn: Optional[ScoreFn] = None,
) -> Tuple[EvaluationLog, str, bool, List[str]]:
    """Search ``variables`` and return ``(log, method, solver_success, warnings)``."""
    warnings: List[str] = []
    log = EvaluationLog(variables)
    evaluate = make_evaluator(
        fit,
        baseline,
        variables,
        linear,
        callables,
        objective,
        target,
        fixed,
        drop_columns,
        log,
        score_fn=score_fn,
    )
    x_baseline = encode_row(baseline, variables)
    evaluate(x_baseline)

    if not any(not var.fixed for var in variables):
        return log, "enumeration", True, warnings

    discrete = []
    grids: List[List[Any]] = []
    enumerable = True
    for var in variables:
        if var.kind == "continuous" or var.fixed:
            continue
        levels = _enumerable_levels(var)
        if levels is None:
            enumerable = False
            break
        discrete.append(var)
        grids.append(levels)

    n_combos = 1
    for levels in grids:
        n_combos *= max(len(levels), 1)

    if discrete and enumerable and n_combos <= CATEGORICAL_ENUM_CAP:
        continuous_vars = [var for var in variables if var.kind == "continuous" and not var.fixed]
        if not continuous_vars:
            _evaluate_grid(
                fit,
                baseline,
                discrete,
                grids,
                linear,
                callables,
                objective,
                target,
                fixed,
                drop_columns,
                log,
                score_fn,
            )
            return log, "enumeration", True, warnings
        inner_success = _enumerate_then_search(
            fit,
            baseline,
            discrete,
            grids,
            continuous_vars,
            linear,
            callables,
            objective,
            target,
            fixed,
            n_starts,
            max_evals,
            seed,
            drop_columns,
            log,
            score_fn,
        )
        return log, "enumeration+differential_evolution+polish", inner_success, warnings

    if any(var.kind == "categorical" and not var.fixed for var in variables) and (
        not enumerable or n_combos > CATEGORICAL_ENUM_CAP
    ):
        warnings.append(
            "Categorical combinations exceed the enumeration cap "
            f"({CATEGORICAL_ENUM_CAP}); levels are integer-encoded inside "
            "differential evolution."
        )

    _x, success, de_warnings = _run_de(evaluate, variables, x_baseline, n_starts, max_evals, seed)
    warnings.extend(de_warnings)
    return log, "differential_evolution+polish", success, warnings


def _locked_rows(
    discrete: Sequence[DecisionVar],
    grids: Sequence[Sequence[Any]],
):
    names = [var.name for var in discrete]
    for combo in itertools.product(*grids):
        yield dict(zip(names, combo))


def _evaluate_grid(
    fit: Any,
    baseline: Dict[str, Any],
    discrete: Sequence[DecisionVar],
    grids: Sequence[Sequence[Any]],
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    drop_columns: Sequence[str],
    log: EvaluationLog,
    score_fn: Optional[ScoreFn],
) -> None:
    """Score every discrete combination. There is no continuous coordinate."""
    for locked_values in _locked_rows(discrete, grids):
        sub_log = EvaluationLog(discrete)
        locked = dict(fixed or {})
        locked.update(locked_values)
        sub_eval = make_evaluator(
            fit,
            baseline,
            discrete,
            linear,
            callables,
            objective,
            target,
            locked,
            drop_columns,
            sub_log,
            score_fn=score_fn,
        )
        # fixed= overrides the decoded vector, so the zero vector is enough.
        sub_eval(np.zeros(len(discrete), dtype=float))
        for record in sub_log.rows:
            values = {name: record.get(name, locked_values.get(name)) for name in locked_values}
            log.append(values, record["predicted"], record["objective"], record["violation"])
        for values, exc in sub_log.errors:
            log.errors.append(({**values, **locked_values}, exc))


def _enumerate_then_search(
    fit: Any,
    baseline: Dict[str, Any],
    discrete: Sequence[DecisionVar],
    grids: Sequence[Sequence[Any]],
    continuous_vars: Sequence[DecisionVar],
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
    objective: str,
    target: Optional[float],
    fixed: Optional[Dict[str, Any]],
    n_starts: int,
    max_evals: int,
    seed: Optional[int],
    drop_columns: Sequence[str],
    log: EvaluationLog,
    score_fn: Optional[ScoreFn],
) -> bool:
    """Enumerate discrete combinations and run DE on the continuous coordinates.

    Returns True only when every combination's differential evolution
    reported success.
    """
    combos = list(_locked_rows(discrete, grids))
    per_combo_budget = max(int(n_starts), int(max_evals) // max(len(combos), 1))
    all_success = True
    for combo_index, locked_values in enumerate(combos):
        locked = dict(fixed or {})
        locked.update(locked_values)
        sub_log = EvaluationLog(list(continuous_vars))
        sub_eval = make_evaluator(
            fit,
            baseline,
            continuous_vars,
            linear,
            callables,
            objective,
            target,
            locked,
            drop_columns,
            sub_log,
            score_fn=score_fn,
        )
        x0 = encode_row(baseline, continuous_vars)
        sub_seed = None if seed is None else int(seed) + combo_index
        _x, success, _de_warnings = _run_de(
            sub_eval, continuous_vars, x0, n_starts, per_combo_budget, sub_seed
        )
        all_success = all_success and bool(success)
        for record in sub_log.rows:
            values = {var.name: record[var.name] for var in continuous_vars}
            values.update(locked_values)
            log.append(values, record["predicted"], record["objective"], record["violation"])
        for values, exc in sub_log.errors:
            log.errors.append(({**values, **locked_values}, exc))
    return all_success
