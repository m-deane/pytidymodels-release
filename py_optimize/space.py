"""Decision-variable specs: bounds, integers, categorical levels, and paths.

Scalar specs are unchanged: ``(low, high)``, ``(low, high, "integer")``, a list
of levels, or a dict with ``low`` / ``high`` (or ``lb`` / ``ub``). Horizon
search uses the helpers below. They are importable from this module and are
not part of ``py_optimize.__all__``.

``expand_path_vars`` repeats each column across ``horizon`` steps. A path spec
may also use ``{"bounds": spec}``, where ``spec`` is any scalar form, applied
at every step. ``horizon=1`` keeps today's names, kinds, and bounds.

``encode_path`` turns a horizon-length frame into a search vector.
``decode_path`` turns that vector, plus a baseline row or ``new_data``, back
into a frame with one row per step. History labels use ``DecisionVar.path_label``
(``price[t=2]`` when ``step`` is set). Steps are 0-based. Order is column
insertion order, then step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

_INTEGER_MARKERS = ("integer", "int")


@dataclass
class DecisionVar:
    """One raw input the search is allowed to change."""

    name: str
    kind: str  # "continuous", "integer", "categorical"
    low: Optional[float] = None
    high: Optional[float] = None
    levels: Optional[List[Any]] = None
    step: Optional[int] = None

    @property
    def path_label(self) -> str:
        """Readable history name. ``price[t=2]`` when ``step`` is set."""
        if self.step is None:
            return self.name
        return f"{self.name}[t={self.step}]"

    @property
    def fixed(self) -> bool:
        """True when the spec leaves only one feasible value."""
        if self.kind == "categorical":
            return self.levels is not None and len(self.levels) <= 1
        return self.low is not None and self.high is not None and self.low == self.high


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, (str, bytes)):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(float(value))


def _as_levels(values: Sequence[Any]) -> List[Any]:
    levels: List[Any] = []
    for value in values:
        if value not in levels:
            levels.append(value)
    if not levels:
        raise ValueError("categorical decision variable needs at least one level")
    return levels


def parse_decision_vars(spec: Dict[str, Any]) -> List[DecisionVar]:
    """Parse the ``decision_vars`` mapping into ordered ``DecisionVar`` objects.

    Insertion order is preserved. A list (or a tuple that is not a numeric
    bound) is a set of categorical levels. ``(low, high)`` is continuous.
    ``(low, high, "integer")`` and ``{"type": "integer", ...}`` are integer
    bounds.
    """
    if not isinstance(spec, dict) or not spec:
        raise ValueError("decision_vars must be a non-empty mapping of column to bounds or levels")

    parsed: List[DecisionVar] = []
    for name, raw in spec.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"decision variable name must be a non-empty string, got {name!r}")
        parsed.append(_parse_one(name, raw))
    return parsed


def _parse_one(name: str, raw: Any) -> DecisionVar:
    if isinstance(raw, dict):
        return _parse_dict(name, raw)
    if isinstance(raw, tuple) and len(raw) in (2, 3) and _is_number(raw[0]) and _is_number(raw[1]):
        return _parse_numeric_tuple(name, raw)
    if isinstance(raw, (list, tuple)):
        return DecisionVar(name=name, kind="categorical", levels=_as_levels(list(raw)))
    raise ValueError(
        f"decision variable {name!r} has unsupported bound spec {raw!r}. "
        "Use (low, high), (low, high, 'integer'), a dict, or a list of levels."
    )


def _parse_dict(name: str, raw: Dict[str, Any]) -> DecisionVar:
    kind = str(raw.get("type", raw.get("kind", "continuous"))).lower()
    if kind in ("categorical", "factor"):
        levels = raw.get("levels", raw.get("values"))
        if levels is None:
            raise ValueError(f"categorical decision variable {name!r} needs 'levels'")
        return DecisionVar(name=name, kind="categorical", levels=_as_levels(list(levels)))
    if "low" not in raw and "lb" not in raw:
        raise ValueError(f"decision variable {name!r} needs 'low' and 'high' bounds")
    if "high" not in raw and "ub" not in raw:
        raise ValueError(f"decision variable {name!r} needs a 'high' bound")
    low = float(raw["low"] if "low" in raw else raw["lb"])
    high = float(raw["high"] if "high" in raw else raw["ub"])
    _check_bounds(name, low, high)
    if kind in _INTEGER_MARKERS:
        _check_integer_bounds(name, low, high)
        return DecisionVar(name=name, kind="integer", low=low, high=high)
    if kind not in ("continuous", "float", "real", "numeric"):
        raise ValueError(f"decision variable {name!r} has unknown type {kind!r}")
    return DecisionVar(name=name, kind="continuous", low=low, high=high)


def _parse_numeric_tuple(name: str, raw: Tuple[Any, ...]) -> DecisionVar:
    low = float(raw[0])
    high = float(raw[1])
    _check_bounds(name, low, high)
    if len(raw) == 2:
        return DecisionVar(name=name, kind="continuous", low=low, high=high)
    marker = raw[2]
    if isinstance(marker, str) and marker.lower() in _INTEGER_MARKERS:
        _check_integer_bounds(name, low, high)
        return DecisionVar(name=name, kind="integer", low=low, high=high)
    raise ValueError(
        f"decision variable {name!r}: a third tuple entry must be 'integer', got {marker!r}"
    )


def _check_bounds(name: str, low: float, high: float) -> None:
    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError(f"decision variable {name!r} bounds must be finite, got {(low, high)}")
    if low > high:
        raise ValueError(f"decision variable {name!r} has low > high ({low} > {high})")


def integer_limits(low: float, high: float) -> tuple[int, int]:
    """Inclusive integers inside ``[low, high]``.

    A bound that is an integer, up to floating-point noise, stays that integer.
    ``lo > hi`` means the interval contains no integer.
    """
    tol = 1e-8 * max(1.0, abs(low), abs(high))
    return math.ceil(low - tol), math.floor(high + tol)


def snap_integer(value: Any, low: float | None, high: float | None) -> int:
    """Nearest integer to ``value`` that still lies inside ``[low, high]``."""
    if low is None or high is None:
        raise ValueError("integer decision variable is missing bounds")
    lo_i, hi_i = integer_limits(float(low), float(high))
    if lo_i > hi_i:
        raise ValueError(f"no integer lies inside bounds {(low, high)}")
    snapped = int(np.rint(float(value)))
    if snapped < lo_i:
        return lo_i
    if snapped > hi_i:
        return hi_i
    return snapped


def _check_integer_bounds(name: str, low: float, high: float) -> None:
    lo_i, hi_i = integer_limits(low, high)
    if lo_i > hi_i:
        raise ValueError(
            f"decision variable {name!r} has no integer inside bounds {(low, high)}. "
            "Widen the bounds or drop the 'integer' marker."
        )


def project_vector(vector: np.ndarray, variables: Sequence[DecisionVar]) -> np.ndarray:
    """Clip a search vector onto bounds. Integers and categorical indexes are rounded."""
    out = np.array(vector, dtype=float, copy=True)
    for index, var in enumerate(variables):
        if var.kind == "categorical":
            last = float(len(var.levels) - 1)
            out[index] = float(np.clip(np.rint(out[index]), 0.0, last))
        elif var.kind == "integer":
            out[index] = float(snap_integer(out[index], var.low, var.high))
        else:
            out[index] = float(np.clip(out[index], var.low, var.high))
    return out


def decode_vector(vector: np.ndarray, variables: Sequence[DecisionVar]) -> Dict[str, Any]:
    """Map a (possibly unprojected) search vector to raw column values."""
    projected = project_vector(vector, variables)
    values: Dict[str, Any] = {}
    for index, var in enumerate(variables):
        if var.kind == "categorical":
            values[var.name] = var.levels[int(projected[index])]
        elif var.kind == "integer":
            values[var.name] = int(projected[index])
        else:
            values[var.name] = float(projected[index])
    return values


def encode_row(row: Dict[str, Any], variables: Sequence[DecisionVar]) -> np.ndarray:
    """Encode a baseline row into a search vector, using midpoints for missing keys."""
    encoded = np.zeros(len(variables), dtype=float)
    for index, var in enumerate(variables):
        raw = row.get(var.name, None)
        missing = raw is None or (isinstance(raw, float) and np.isnan(raw))
        if var.kind == "categorical":
            if missing:
                encoded[index] = 0.0
                continue
            levels = list(var.levels)
            if raw in levels:
                encoded[index] = float(levels.index(raw))
                continue
            matched = None
            for level_index, level in enumerate(levels):
                try:
                    if float(level) == float(raw):
                        matched = level_index
                        break
                except (TypeError, ValueError):
                    continue
            encoded[index] = float(0 if matched is None else matched)
        elif missing:
            encoded[index] = 0.5 * (float(var.low) + float(var.high))
        else:
            encoded[index] = float(raw)
    return project_vector(encoded, variables)


def search_bounds(variables: Sequence[DecisionVar]) -> List[Tuple[float, float]]:
    """Box bounds parallel to ``variables`` (categorical bounds are indexes)."""
    bounds: List[Tuple[float, float]] = []
    for var in variables:
        if var.kind == "categorical":
            bounds.append((0.0, float(len(var.levels) - 1)))
        else:
            bounds.append((float(var.low), float(var.high)))
    return bounds


def expand_path_vars(decision_vars: Dict[str, Any], horizon: int) -> List[DecisionVar]:
    """Repeat each decision column once per horizon step.

    ``horizon`` is an int >= 1. ``horizon=1`` matches ``parse_decision_vars``
    on names, kinds, bounds, and levels. Each result sets ``step`` to
    ``0 .. horizon - 1``. Columns stay in insertion order, and the steps of
    one column are contiguous.

    ``{"bounds": spec}`` applies scalar ``spec`` at every step. ``spec`` may
    be ``(low, high)``, ``(low, high, "integer")``, a list of levels, or a
    bounds dict. Passing ``type`` / ``kind`` of ``integer`` with a two-number
    ``bounds`` tuple marks the column integer.
    """
    count = _require_horizon(horizon)
    scalar = parse_decision_vars(_normalize_path_spec(decision_vars))
    expanded: List[DecisionVar] = []
    for var in scalar:
        for step in range(count):
            expanded.append(replace(var, step=step))
    return expanded


def encode_path(frame: Any, variables: Sequence[DecisionVar]) -> np.ndarray:
    """Encode decision columns of a horizon frame into a search vector.

    Row ``i`` is step ``i``. Vector order matches ``variables``. Missing
    cells use the same midpoint / first-level rule as ``encode_row``.
    """
    table = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    horizon = _path_horizon(variables)
    if len(table) != horizon:
        raise ValueError(
            f"path frame has {len(table)} rows but the decision path has horizon {horizon}"
        )
    encoded = np.zeros(len(variables), dtype=float)
    for index, var in enumerate(variables):
        step = 0 if var.step is None else int(var.step)
        if step < 0 or step >= horizon:
            raise ValueError(f"{var.path_label} step {step} is outside horizon {horizon}")
        if var.name in table.columns:
            cell = _python_cell(table.iloc[step][var.name])
        else:
            cell = None
        encoded[index] = float(encode_row({var.name: cell}, [var])[0])
    return encoded


def decode_path(
    vector: np.ndarray,
    variables: Sequence[DecisionVar],
    baseline: Any = None,
    new_data: Any = None,
) -> pd.DataFrame:
    """Build a horizon-length frame from a search vector.

    ``new_data`` supplies one row per step and keeps non-decision columns.
    Otherwise a single ``baseline`` row (mapping or one-row frame) is
    repeated. Decision columns are overwritten from ``vector``. When both
    are passed, ``new_data`` is the template.
    """
    horizon = _path_horizon(variables)
    flat = np.asarray(vector, dtype=float).reshape(-1)
    if flat.size != len(variables):
        raise ValueError(
            f"search vector length {flat.size} does not match {len(variables)} path variables"
        )
    by_step: List[Dict[str, Any]] = [{} for _ in range(horizon)]
    for index, var in enumerate(variables):
        step = 0 if var.step is None else int(var.step)
        if step < 0 or step >= horizon:
            raise ValueError(f"{var.path_label} step {step} is outside horizon {horizon}")
        one = np.array([flat[index]], dtype=float)
        decoded = decode_vector(one, [var])
        by_step[step][var.name] = decoded[var.name]

    rows: List[Dict[str, Any]] = []
    for step, base in enumerate(_base_rows(horizon, baseline, new_data)):
        row = dict(base)
        row.update(by_step[step])
        rows.append(row)
    return pd.DataFrame(rows)


def _require_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        raise TypeError(f"horizon must be an int, got {horizon!r}")
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    return horizon


def _normalize_path_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(spec, dict):
        return spec
    return {name: _unwrap_bounds(raw) for name, raw in spec.items()}


def _unwrap_bounds(raw: Any) -> Any:
    """Turn ``{"bounds": scalar_spec}`` into that scalar spec."""
    if not isinstance(raw, dict) or "bounds" not in raw:
        return raw
    if any(key in raw for key in ("low", "lb", "high", "ub", "levels", "values")):
        return raw
    bounds = raw["bounds"]
    kind = str(raw.get("type", raw.get("kind", ""))).lower()
    if (
        kind in _INTEGER_MARKERS
        and isinstance(bounds, tuple)
        and len(bounds) == 2
        and _is_number(bounds[0])
        and _is_number(bounds[1])
    ):
        return (bounds[0], bounds[1], "integer")
    return bounds


def _path_horizon(variables: Sequence[DecisionVar]) -> int:
    steps = [var.step for var in variables if var.step is not None]
    if not steps:
        return 1
    if any(step < 0 for step in steps):
        raise ValueError("decision variable step must be >= 0")
    return max(steps) + 1


def _base_rows(horizon: int, baseline: Any, new_data: Any) -> List[Dict[str, Any]]:
    if new_data is not None:
        frame = new_data if isinstance(new_data, pd.DataFrame) else pd.DataFrame(new_data)
        if len(frame) != horizon:
            raise ValueError(f"new_data has {len(frame)} rows; a horizon path needs {horizon}")
        return [_row_dict(frame.iloc[index]) for index in range(horizon)]
    if baseline is None:
        return [{} for _ in range(horizon)]
    if isinstance(baseline, pd.DataFrame):
        if len(baseline) != 1:
            raise ValueError("baseline must be one row when expanding a horizon path")
        row = _row_dict(baseline.iloc[0])
    else:
        row = {str(key): _python_cell(value) for key, value in dict(baseline).items()}
    return [dict(row) for _ in range(horizon)]


def _row_dict(row: Any) -> Dict[str, Any]:
    raw = row.to_dict()
    return {str(key): _python_cell(value) for key, value in raw.items()}


def _python_cell(value: Any) -> Any:
    if value is None or isinstance(value, (str, bytes, bool)):
        return value
    try:
        if bool(pd.isna(value)):
            return None
    except (TypeError, ValueError):
        pass
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (ValueError, AttributeError):
            return value
    return value
