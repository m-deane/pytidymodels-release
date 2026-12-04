"""Expected-sign shortcut and the sign-check table.

Signs are a ``{column: +1 | -1 | 0}`` mapping. ``+1`` means the outcome rises
when the column rises. Callers pass ``expected_signs=`` directly. When prompt
B's ``WorkflowFit.expected_signs`` attribute is present it is read the same
way; this module does not import that attribute's defining module.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from py_optimize.result import SIGN_CHECK_COLUMNS, empty_sign_check
from py_optimize.space import DecisionVar


def resolve_expected_signs(
    fit: Any, explicit: Optional[Dict[str, Any]]
) -> Optional[Dict[str, int]]:
    """Prefer the explicit argument, then ``fit.expected_signs`` when it is set."""
    if explicit is not None:
        return _coerce_signs(explicit)
    found = getattr(fit, "expected_signs", None)
    if not found:
        return None
    return _coerce_signs(dict(found))


def _coerce_signs(signs: Dict[str, Any]) -> Dict[str, int]:
    if not isinstance(signs, dict):
        raise ValueError(
            "expected_signs must be a dict of column name to +1, -1, or 0, "
            f"got {type(signs).__name__}"
        )
    coerced: Dict[str, int] = {}
    for name, raw in signs.items():
        try:
            value = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"expected sign for {name!r} must be +1, -1, or 0, got {raw!r}"
            ) from exc
        if value not in (-1, 0, 1):
            raise ValueError(f"expected sign for {name!r} must be +1, -1, or 0, got {value}")
        coerced[str(name)] = value
    return coerced


def monotone_assignment(
    variables: Sequence[DecisionVar],
    signs: Optional[Dict[str, int]],
    objective: str,
    has_constraints: bool,
) -> Optional[Dict[str, float]]:
    """Bound for one unconstrained continuous variable, or None.

    The bound follows the expected sign and the objective, not the fitted
    slope. Maximize with ``+1`` (minimize with ``-1``) takes the upper bound;
    the opposite pairing takes the lower bound. Anything other than a single
    free continuous variable, or any constraint, skips the shortcut.
    """
    if not signs or has_constraints or objective not in ("maximize", "minimize"):
        return None
    free = [var for var in variables if not var.fixed]
    if len(free) != 1 or free[0].kind != "continuous":
        return None
    var = free[0]
    sign = int(signs.get(var.name, 0))
    if sign == 0:
        return None
    take_high = (objective == "maximize" and sign > 0) or (objective == "minimize" and sign < 0)
    return {var.name: float(var.high if take_high else var.low)}


def build_sign_check(
    variables: Sequence[DecisionVar],
    baseline_values: Dict[str, Any],
    best_inputs: Dict[str, Any],
    signs: Optional[Dict[str, int]],
) -> pd.DataFrame:
    """One row per signed decision variable. Empty when no signs were supplied."""
    if not signs:
        return empty_sign_check()
    rows: List[Dict[str, Any]] = []
    names = {var.name for var in variables}
    for name, expected in signs.items():
        if name not in names:
            continue
        before = baseline_values.get(name)
        after = best_inputs.get(name)
        direction = _direction(before, after)
        contradicts = bool(expected != 0 and direction != 0 and direction != expected)
        rows.append(
            {
                "variable": name,
                "baseline": before,
                "recommended": after,
                "expected_sign": int(expected),
                "direction": int(direction),
                "contradicts": contradicts,
            }
        )
    if not rows:
        return empty_sign_check()
    return pd.DataFrame(rows, columns=SIGN_CHECK_COLUMNS)


def _direction(before: Any, after: Any) -> int:
    try:
        delta = float(after) - float(before)
    except (TypeError, ValueError):
        return 0
    if abs(delta) <= 1e-8:
        return 0
    return 1 if delta > 0 else -1
