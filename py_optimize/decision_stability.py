"""How far a chosen decision moves when a context column is shocked.

``decision_stability`` solves once with :func:`py_optimize.optimize_inputs`,
scores that point with :func:`py_sensitivity.sensitivity` (``oat`` or
``tornado``), then solves again at each non-zero shock of each context
column. Shocks use :func:`py_sensitivity.engines.scenario._apply_shock`, the
same rule those engines apply to a column.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from py_optimize.optimize import optimize_inputs
from py_optimize.predict import baseline_row, is_nested, outcome_name
from py_optimize.result import OptimizeResult
from py_sensitivity import sensitivity
from py_sensitivity.engines.scenario import SHOCK_TYPES, _apply_shock

_SENSITIVITY_METHODS = ("oat", "tornado")
_DEFAULT_OAT_GRID = (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2)
_SHIFT_COLUMNS = ["context", "shock", "variable", "chosen", "shocked", "delta"]


@dataclass
class DecisionStability:
    """The first solution, the sensitivity result at that point, and the shifts.

    ``shifts`` has one row per context column, shock and decision variable.
    ``chosen`` is the decision from the unshocked baseline. ``shocked`` is the
    decision after that context shock. ``delta`` is ``shocked - chosen``.
    """

    chosen: OptimizeResult
    at_choice: Any
    shifts: pd.DataFrame
    sensitivity_method: str

    def to_frame(self) -> pd.DataFrame:
        """Copy of ``shifts``."""
        return self.shifts.copy()

    def to_dict(self) -> Dict[str, Any]:
        """Plain payload: the chosen inputs, the shift rows, and the at-choice scores."""
        scores = getattr(self.at_choice, "scores", None)
        return {
            "best_inputs": dict(self.chosen.best_inputs),
            "method": self.chosen.method,
            "sensitivity_method": self.sensitivity_method,
            "predicted": self.chosen.predicted,
            "shifts": self.shifts.to_dict(orient="records"),
            "at_choice": None if scores is None else scores.to_dict(orient="records"),
        }


def decision_stability(
    fit: Any,
    baseline: Any,
    decision_vars: Dict[str, Any],
    data: pd.DataFrame,
    *,
    context: Optional[Sequence[str]] = None,
    sensitivity_method: str = "oat",
    shock_grid: Optional[Sequence[float]] = None,
    shock_pct: float = 0.10,
    shock_type: str = "proportional",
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
) -> DecisionStability:
    """Solve, score the chosen point, and re-solve under context shocks.

    ``baseline`` is the row ``optimize_inputs`` starts from. ``data`` is the
    frame passed to ``sensitivity`` after the decision columns are set to the
    chosen values (one row, the first row of ``data``, with the baseline
    written over it). ``context`` names columns of ``baseline`` to shock. When
    it is omitted, every numeric baseline column other than the decision
    variables, the outcome and ``fixed`` is a context column.

    A nested fit needs ``group=``. ``sensitivity_method`` is ``oat`` (shocks
    from ``shock_grid``, default the seven-point OAT grid) or ``tornado``
    (shocks ``-shock_pct`` and ``shock_pct``).
    """
    if sensitivity_method not in _SENSITIVITY_METHODS:
        raise ValueError(
            "sensitivity_method must be one of "
            f"{_SENSITIVITY_METHODS}, got {sensitivity_method!r}."
        )
    if shock_type not in SHOCK_TYPES:
        raise ValueError(f"shock_type must be one of {SHOCK_TYPES}, got {shock_type!r}.")
    if is_nested(fit) and group is None:
        raise ValueError(
            "decision_stability does not stack nested groups. "
            "Pass group= to select one fitted group."
        )
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("data must be a non-empty DataFrame.")
    row_values = baseline_row(baseline)
    grid = _shock_values(sensitivity_method, shock_grid, shock_pct)
    names = list(decision_vars)
    missing = [name for name in names if name not in data.columns]
    if missing:
        raise ValueError(
            f"decision columns {missing} are not in data, so the chosen point " "cannot be scored."
        )

    chosen = optimize_inputs(
        fit,
        row_values,
        decision_vars,
        objective=objective,
        target=target,
        constraints=constraints,
        fixed=fixed,
        method=method,
        n_starts=n_starts,
        max_evals=max_evals,
        seed=seed,
        group=group,
        expected_signs=expected_signs,
    )
    if any(isinstance(value, dict) for value in chosen.best_inputs.values()):
        raise ValueError(
            "decision_stability needs one decision vector. "
            "Pass group= so best_inputs is a single group's values."
        )

    at_choice = sensitivity(
        fit,
        _row_at_choice(data, row_values, chosen.best_inputs),
        method=sensitivity_method,
        variables=names,
        shock_type=shock_type,
        caveats=False,
        random_state=0 if seed is None else seed,
        **_sensitivity_kwargs(sensitivity_method, grid, shock_pct),
    )
    context_cols = _context_columns(fit, row_values, names, fixed, context)
    shifts = _rescore(
        fit,
        row_values,
        decision_vars,
        names,
        context_cols,
        grid,
        shock_type,
        chosen,
        objective,
        target,
        constraints,
        fixed,
        method,
        n_starts,
        max_evals,
        seed,
        group,
        expected_signs,
    )
    return DecisionStability(
        chosen=chosen,
        at_choice=at_choice,
        shifts=shifts,
        sensitivity_method=sensitivity_method,
    )


def _shock_values(
    sensitivity_method: str,
    shock_grid: Optional[Sequence[float]],
    shock_pct: float,
) -> Tuple[float, ...]:
    if sensitivity_method == "tornado":
        if shock_grid is not None:
            raise ValueError(
                "shock_grid applies to sensitivity_method='oat'. Tornado uses shock_pct."
            )
        if isinstance(shock_pct, bool) or not isinstance(shock_pct, (int, float)) or shock_pct <= 0:
            raise ValueError(f"shock_pct must be a positive number, got {shock_pct!r}.")
        return (-float(shock_pct), float(shock_pct))
    if shock_grid is None:
        return _DEFAULT_OAT_GRID
    values = tuple(float(value) for value in shock_grid)
    if len(values) < 2:
        raise ValueError("shock_grid needs at least two shocks.")
    return values


def _sensitivity_kwargs(
    sensitivity_method: str, grid: Sequence[float], shock_pct: float
) -> Dict[str, Any]:
    if sensitivity_method == "oat":
        return {"shock_grid": tuple(grid)}
    return {"shock_pct": float(shock_pct)}


def _row_at_choice(
    data: pd.DataFrame, baseline: Mapping[str, Any], best_inputs: Mapping[str, Any]
) -> pd.DataFrame:
    row = data.iloc[[0]].copy()
    for name, value in baseline.items():
        if name in row.columns:
            row[name] = value
    for name, value in best_inputs.items():
        if name in row.columns:
            row[name] = value
    return row


def _context_columns(
    fit: Any,
    baseline: Mapping[str, Any],
    decisions: Sequence[str],
    fixed: Optional[Mapping[str, Any]],
    context: Optional[Sequence[str]],
) -> List[str]:
    held = set(fixed or ())
    outcome = outcome_name(fit)
    blocked = set(decisions) | held
    if outcome:
        blocked.add(outcome)
    if context is None:
        return [
            name for name, value in baseline.items() if name not in blocked and _is_number(value)
        ]
    unknown = [name for name in context if name not in baseline]
    if unknown:
        raise ValueError(
            f"context columns {unknown} are not in baseline. "
            "Shock a column the optimiser actually receives."
        )
    overlap = [name for name in context if name in set(decisions) or name in held]
    if overlap:
        raise ValueError(
            f"context columns {overlap} are decision variables or fixed. "
            "A shocked column has to stay outside the search."
        )
    if outcome and outcome in context:
        raise ValueError(f"context includes the outcome {outcome!r}. Pass a predictor column.")
    for name in context:
        if not _is_number(baseline[name]):
            raise ValueError(
                f"context column {name!r} has value {baseline[name]!r}, which is not numeric."
            )
    return list(context)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _rescore(
    fit: Any,
    baseline: Dict[str, Any],
    decision_vars: Dict[str, Any],
    names: Sequence[str],
    context_cols: Sequence[str],
    grid: Sequence[float],
    shock_type: str,
    chosen: OptimizeResult,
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
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for column in context_cols:
        for shock in grid:
            if abs(float(shock)) <= 1e-15:
                continue
            shocked_value = float(
                _apply_shock(
                    pd.Series([baseline[column]], dtype=float), float(shock), shock_type
                ).iloc[0]
            )
            moved = dict(baseline)
            moved[column] = shocked_value
            again = optimize_inputs(
                fit,
                moved,
                decision_vars,
                objective=objective,
                target=target,
                constraints=constraints,
                fixed=fixed,
                method=method,
                n_starts=n_starts,
                max_evals=max_evals,
                seed=seed,
                group=group,
                expected_signs=expected_signs,
            )
            for name in names:
                original = chosen.best_inputs[name]
                updated = again.best_inputs[name]
                rows.append(
                    {
                        "context": column,
                        "shock": float(shock),
                        "variable": name,
                        "chosen": original,
                        "shocked": updated,
                        "delta": float(updated) - float(original),
                    }
                )
    return pd.DataFrame(rows, columns=_SHIFT_COLUMNS)
