"""Linear, callable, ramp, and cumulative constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence
from typing import Tuple, Union, cast

import numpy as np

ConstraintFn = Callable[[Dict[str, Any]], float]


@dataclass
class LinearConstraint:
    """``lb <= sum(coef[name] * row[name]) <= ub``."""

    coef: Dict[str, float]
    lb: Optional[float]
    ub: Optional[float]


def parse_constraints(
    constraints: Any,
) -> Tuple[List[LinearConstraint], List[ConstraintFn]]:
    """Split a constraint spec into linear dicts and ``g(row) <= 0`` callables."""
    if constraints is None:
        return [], []
    items = constraints if isinstance(constraints, (list, tuple)) else [constraints]
    linear: List[LinearConstraint] = []
    callables: List[ConstraintFn] = []
    for item in items:
        if callable(item):
            callables.append(item)
            continue
        if isinstance(item, dict) and item.get("type") in {"ramp", "cumulative"}:
            kind = item.get("type")
            raise ValueError(
                f"constraint type {kind!r} is a horizon constraint and has no 'coef' "
                "for a one-row search. Pass it to optimize_path, or to "
                "optimize_desirability with new_data=."
            )
        if isinstance(item, dict) and "coef" in item:
            if item.get("lb") is None and item.get("ub") is None:
                raise ValueError("linear constraint needs 'lb', 'ub', or both")
            coef = {str(key): float(value) for key, value in dict(item["coef"]).items()}
            if not coef:
                raise ValueError("linear constraint 'coef' must name at least one column")
            lb = None if item.get("lb") is None else float(item["lb"])
            ub = None if item.get("ub") is None else float(item["ub"])
            if lb is not None and ub is not None and lb > ub:
                raise ValueError(f"linear constraint has lb > ub ({lb} > {ub})")
            linear.append(LinearConstraint(coef=coef, lb=lb, ub=ub))
            continue
        raise ValueError(
            "each constraint must be a callable g(row) <= 0 or a dict "
            "{'coef': {...}, 'lb': ..., 'ub': ...}"
        )
    return linear, callables


def _dot(coef: Dict[str, float], row: Dict[str, Any]) -> float:
    total = 0.0
    for name, weight in coef.items():
        if name not in row:
            raise ValueError(
                f"linear constraint references {name!r}, which is not in the candidate row. "
                "Put it in baseline, fixed, or decision_vars."
            )
        total += weight * float(row[name])
    return total


def violation(
    row: Dict[str, Any],
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
) -> float:
    """Total positive violation. Zero means the row is feasible."""
    total = 0.0
    for spec in linear:
        value = _dot(spec.coef, row)
        if spec.lb is not None and value < spec.lb:
            total += float(spec.lb - value)
        if spec.ub is not None and value > spec.ub:
            total += float(value - spec.ub)
    for fn in callables:
        value = float(fn(dict(row)))
        if not np.isfinite(value):
            total += 1e6
        elif value > 0.0:
            total += value
    return float(total)


def assert_known_columns(
    linear: Sequence[LinearConstraint],
    known: Sequence[str],
) -> None:
    """Raise before the search if a linear constraint names an unknown column."""
    known_set = set(known)
    for spec in linear:
        missing = [name for name in spec.coef if name not in known_set]
        if missing:
            raise ValueError(
                "linear constraint references columns that are not decision variables "
                f"or baseline columns: {missing}"
            )


@dataclass
class RampConstraint:
    """``|x[t] - x[t - 1]| <= max_delta`` on one column."""

    column: str
    max_delta: float


@dataclass
class CumulativeConstraint:
    """``lb <= sum(column) <= ub`` down the path. Either bound may be unset."""

    column: str
    lb: Optional[float]
    ub: Optional[float]


PathConstraint = Union[RampConstraint, CumulativeConstraint]


def parse_path_constraints(constraints: Any) -> List[PathConstraint]:
    """Parse ``ramp`` and ``cumulative`` dicts.

    ``parse_constraints`` still returns ``(linear, callables)``. Pass ramp
    and cumulative specs here instead of changing that two-tuple.
    """
    if constraints is None:
        return []
    if isinstance(constraints, (list, tuple)):
        items: List[Any] = list(constraints)
    else:
        items = [constraints]
    return [_parse_one_path_constraint(item) for item in items]


def _parse_one_path_constraint(item: Any) -> PathConstraint:
    if not isinstance(item, dict) or "type" not in item:
        raise ValueError("path constraint needs type 'ramp' or 'cumulative'")
    kind = item["type"]
    if kind == "ramp":
        return _parse_ramp(item)
    if kind == "cumulative":
        return _parse_cumulative(item)
    raise ValueError(f"unknown path constraint type {kind!r}")


def _parse_ramp(item: Dict[str, Any]) -> RampConstraint:
    column = _path_column_name(item, "ramp")
    if "max_delta" not in item or item.get("max_delta") is None:
        raise ValueError("ramp constraint needs 'max_delta'")
    max_delta = _finite_number(item["max_delta"], "max_delta")
    if max_delta < 0.0:
        raise ValueError(f"ramp max_delta must be >= 0, got {max_delta}")
    return RampConstraint(column=column, max_delta=max_delta)


def _parse_cumulative(item: Dict[str, Any]) -> CumulativeConstraint:
    column = _path_column_name(item, "cumulative")
    lb = _optional_bound(item, "lb")
    ub = _optional_bound(item, "ub")
    if lb is None and ub is None:
        raise ValueError("cumulative constraint needs 'lb', 'ub', or both")
    if lb is not None and ub is not None and lb > ub:
        raise ValueError(f"cumulative constraint has lb > ub ({lb} > {ub})")
    return CumulativeConstraint(column=column, lb=lb, ub=ub)


def _path_column_name(item: Dict[str, Any], kind: str) -> str:
    column = item.get("column")
    if not isinstance(column, str) or column == "":
        raise ValueError(f"{kind} constraint needs a non-empty column")
    return column


def _optional_bound(item: Dict[str, Any], key: str) -> Optional[float]:
    if item.get(key) is None:
        return None
    return _finite_number(item[key], key)


def _finite_number(raw: Any, key: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be finite, got {raw!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"{key} must be finite, got {raw!r}")
    return value


def _path_values(frame: Any, column: str) -> List[float]:
    columns = getattr(frame, "columns", None)
    if columns is None or column not in list(columns):
        raise ValueError(f"path column {column!r} is not in the frame")
    values: List[float] = []
    for raw in frame[column]:
        try:
            number = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{column!r} is not numeric") from exc
        values.append(number)
    return values


def path_violation(
    frame: Any,
    linear: Sequence[LinearConstraint],
    callables: Sequence[ConstraintFn],
    path_constraints: Sequence[PathConstraint],
) -> float:
    """Sum of positive violations on a multi-row path.

    Adds each row's :func:`violation`, ramp
    ``sum_t max(0, |x[t] - x[t - 1]| - max_delta)``, and cumulative
    bound violations on the column sum. Zero means the path is feasible.
    """
    total = 0.0
    records = cast(List[Dict[str, Any]], frame.to_dict(orient="records"))
    for row in records:
        total += violation(row, linear, callables)
    for spec in path_constraints:
        if isinstance(spec, RampConstraint):
            total += _ramp_violation(frame, spec)
        elif isinstance(spec, CumulativeConstraint):
            total += _cumulative_violation(frame, spec)
        else:
            raise ValueError(
                "path_constraints must come from parse_path_constraints, "
                f"got {type(spec).__name__}"
            )
    return float(total)


def _ramp_violation(frame: Any, spec: RampConstraint) -> float:
    values = _path_values(frame, spec.column)
    total = 0.0
    for previous, current in zip(values, values[1:]):
        total += max(0.0, abs(current - previous) - spec.max_delta)
    return float(total)


def _cumulative_violation(frame: Any, spec: CumulativeConstraint) -> float:
    total_sum = float(sum(_path_values(frame, spec.column)))
    total = 0.0
    if spec.lb is not None and total_sum < spec.lb:
        total += float(spec.lb - total_sum)
    if spec.ub is not None and total_sum > spec.ub:
        total += float(total_sum - spec.ub)
    return float(total)
