"""Roll a decision path forward with the stored model's ``predict``.

``make_roll_forward_score_fn`` returns a path-aware callable::

    score_fn(path_frame) -> tuple[float, float]

``path_frame`` has one row per horizon step. Each row supplies that step's
decision columns. Outcome-lag columns are not levers. Step 0 copies them
from ``new_data``. Every later step sets lag 1 from the previous prediction
and shifts longer lags (lag ``k`` takes the previous lag ``k - 1``). The
callable calls the stored ``fit.predict`` once per step, through
``predict_row``, and does not call ``fit``, ``last_fit``, ``refit``, or
``update``. It does not replace ``fit.fit``.

The returned :class:`py_optimize.predict.PathScore` unpacks to
``(score, reported_prediction)``. Both values are the point path reduced
by :func:`py_optimize.predict.score_horizon` (default ``reduce="sum"``).
``PathScore.frame`` is that path. Minimize, target, quantile, and CVaR
wrapping stay with the caller, which reads ``frame``.
This helper does not score a baseline path: ``n_evals`` candidates issue
``n_evals * H`` stored ``predict`` calls. A caller that also scores the
baseline path adds at most ``H`` calls (``n_evals * H + H``).

Three kinds of fit are rolled:

* A recipe whose ``step_lag`` builds an outcome lag at predict time. One row can't
  produce a lag, so ``history=`` (trailing raw rows, outcome included, from before the
  horizon) is required. Step ``t`` scores ``history`` plus horizon rows ``0..t`` and
  takes the last prediction. Outcome-lag columns are never written into those frames,
  and any in ``new_data`` are dropped.
* A fit that declares an outcome-lag step but reads the lag as a plain column
  (``apply_at_inference=False``, or a wrapper that declares one). Step 0 copies the
  ``<outcome>_lag_<n>`` values from ``new_data``.
* A formula fit with no outcome-lag step. ``new_data`` columns named
  ``<outcome>_lag_<n>`` are treated as outcome lags and rolled like the previous kind,
  with one ``UserWarning`` per call that names them.

W2-A imports this function when ``roll_forward=True``. It is not exported
from ``py_optimize.__all__``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from py_optimize.predict import (
    PathScore,
    _LAG_NAME,
    _lags_outcome,
    assert_decision_allowed,
    outcome_name,
    predict_last,
    predict_row,
    score_horizon,
)


def make_roll_forward_score_fn(
    fit: Any,
    new_data: pd.DataFrame,
    outcome_col: Optional[str] = None,
    reduce: str = "sum",
    decision_names: Optional[Sequence[str]] = None,
    history: Optional[pd.DataFrame] = None,
) -> Callable[[pd.DataFrame], Tuple[float, float]]:
    """Score a horizon by rolling outcome lags through the stored ``predict``.

    ``decision_names`` lists the levers written from ``path_frame``. When it
    is omitted, columns of ``path_frame`` other than the outcome and its lag
    columns are the levers. Either way, ``assert_decision_allowed`` rejects
    the outcome and outcome lags before a prediction is made.

    Each evaluation re-bakes ``history`` plus the horizon rows at every step, so cost
    grows with ``len(history) * horizon``: pass only the trailing rows the recipe's
    windowed steps need, not the whole training frame. Only the largest
    ``step_lag`` lag is checked against ``len(history)``; a ``step_rolling`` or
    other windowed step needs ``history`` at least as long as its window.

    ``history`` holds trailing raw rows, outcome included, from before the
    horizon. It is required when the fit's recipe builds an outcome lag
    (``step_lag`` on the outcome) and is refused otherwise. A missing
    ``history``, one that lacks the outcome or a raw predictor column, or one
    shorter than the largest lag raises ``ValueError``.

    A formula fit has no lag step to inspect, so ``new_data`` columns named
    ``<outcome>_lag_<n>`` are rolled by name and one ``UserWarning`` lists them.
    """
    if not isinstance(new_data, pd.DataFrame):
        raise TypeError("new_data must be a DataFrame with one row per horizon step")
    if len(new_data) < 1:
        raise ValueError("new_data must contain at least one horizon step")
    template = new_data.reset_index(drop=True)
    outcome = outcome_col if outcome_col is not None else outcome_name(fit)
    levers = list(decision_names) if decision_names is not None else None
    if levers is not None:
        assert_decision_allowed(fit, levers)
    max_lag = _recipe_max_lag(fit, outcome)
    if max_lag is not None and outcome is not None:
        return _recipe_score_fn(fit, template, outcome, reduce, levers, history, max_lag)
    if history is not None:
        raise ValueError(
            "history= applies only to a fit whose recipe builds an outcome lag with step_lag; "
            "this fit does not, so history would be ignored."
        )
    declared = outcome is not None and _lags_outcome(fit, outcome)
    lags = _named_lag_columns(template, outcome)
    rolled = [column for columns in lags.values() for column in columns]
    if not declared and rolled:
        warnings.warn(
            f"{fit.__class__.__name__} declares no outcome-lag step, so new_data columns "
            f"{rolled} are treated as lags of {outcome!r} and rolled forward from row 0. "
            "Rename a column that is not a lag of the outcome.",
            UserWarning,
            stacklevel=2,
        )
        clash = sorted(set(levers or []) & set(rolled))
        if clash:
            raise ValueError(
                f"{clash} are derived from the outcome and cannot be decision variables"
            )

    def score_fn(path_frame: pd.DataFrame) -> Tuple[float, float]:
        if not isinstance(path_frame, pd.DataFrame):
            raise TypeError("path_frame must be a DataFrame with one row per horizon step")
        path = path_frame.reset_index(drop=True)
        horizon = len(template)
        if len(path) != horizon:
            raise ValueError(
                f"path_frame has {len(path)} rows but new_data has {horizon} horizon steps"
            )
        chosen = levers
        if chosen is None:
            chosen = _inferred_levers(path, outcome, lags)
            assert_decision_allowed(fit, chosen)
        state = _initial_lags(template, lags)
        predictions: List[float] = []
        for step in range(horizon):
            row = _row_dict(template, step)
            for name in chosen:
                if name not in path.columns:
                    raise ValueError(f"path_frame is missing decision column {name!r}")
                row[name] = path.iloc[step][name]
            for lag_n, columns in lags.items():
                for column in columns:
                    row[column] = state[lag_n]
            predicted = predict_row(fit, row)
            predictions.append(predicted)
            _advance_lags(state, predicted)
        predicted = pd.DataFrame({".pred": predictions})
        reduced = score_horizon(predicted, reduce=reduce)
        return PathScore(reduced, predicted)

    setattr(score_fn, "rolled_columns", frozenset(rolled))
    return score_fn


def _recipe_max_lag(fit: Any, outcome: Optional[str]) -> Optional[int]:
    """Largest lag of the outcome that a recipe builds at predict time, else ``None``.

    Only a real prepared recipe counts: ``fit.pre.recipe`` is set and the prepared
    lag step runs at inference. A lag step with ``apply_at_inference=False`` reads
    its lag as a plain column, so it takes the named-column route instead.
    """
    if outcome is None:
        return None
    pre = getattr(fit, "pre", None)
    if pre is None or isinstance(pre, str) or getattr(pre, "recipe", None) is None:
        return None
    found: List[int] = []
    for step in getattr(pre, "prepared_steps", None) or []:
        if "lag" not in type(step).__name__.lower():
            continue
        columns = getattr(step, "columns", None) or []
        if isinstance(columns, str):
            columns = [columns]
        if outcome not in columns or not getattr(step, "apply_at_inference", True):
            continue
        lags = getattr(step, "lags", None)
        values = [lags] if isinstance(lags, (int, np.integer)) else list(lags or [])
        found.extend(int(value) for value in values)
    return max(found) if found else None


def _recipe_score_fn(
    fit: Any,
    template: pd.DataFrame,
    outcome: str,
    reduce: str,
    levers: Optional[List[str]],
    history: Optional[pd.DataFrame],
    max_lag: int,
) -> Callable[[pd.DataFrame], Tuple[float, float]]:
    """Roll a fit whose recipe builds the outcome lag: score ``history`` + rows ``0..t``."""
    if history is None:
        raise ValueError(
            f"This fit's recipe builds {outcome!r} lags with step_lag (largest lag {max_lag}), "
            "and one row cannot produce a lag. Pass history= with at least "
            f"{max_lag} trailing raw row(s) (outcome included) from before the horizon."
        )
    if not isinstance(history, pd.DataFrame):
        raise TypeError("history must be a DataFrame of trailing raw rows")
    hist = history.reset_index(drop=True)
    if len(hist) < max_lag:
        raise ValueError(
            f"history has {len(hist)} rows but the recipe's largest {outcome!r} lag is "
            f"{max_lag}; pass history= with at least {max_lag} rows."
        )
    known = _training_columns(fit)
    block = template.drop(
        columns=[
            c
            for c in template.columns
            if _is_outcome_lag(c, outcome) or (known is not None and c not in known)
        ]
    )
    if outcome not in block.columns:
        block = block.assign(**{outcome: np.nan})
    _reject_unknown_levers(levers, known)
    needed = [c for c in block.columns if c != outcome]
    needed += [c for c in (levers or []) if known is None or c in known]
    _check_history(hist, needed, outcome)
    if hist[outcome].tail(max_lag).isna().any():
        raise ValueError(
            f"the last {max_lag} rows of history[{outcome!r}] must be observed, not missing"
        )

    def score_fn(path_frame: pd.DataFrame) -> Tuple[float, float]:
        if not isinstance(path_frame, pd.DataFrame):
            raise TypeError("path_frame must be a DataFrame with one row per horizon step")
        path = path_frame.reset_index(drop=True)
        horizon = len(block)
        if len(path) != horizon:
            raise ValueError(
                f"path_frame has {len(path)} rows but new_data has {horizon} horizon steps"
            )
        chosen = levers
        if chosen is None:
            chosen = [c for c in path.columns if c != outcome and not _is_outcome_lag(c, outcome)]
            assert_decision_allowed(fit, chosen)
        rows = block.copy()
        for name in chosen:
            if name not in path.columns:
                raise ValueError(f"path_frame is missing decision column {name!r}")
            if known is None or name in known:
                rows[name] = path[name].to_numpy()
        columns = list(rows.columns)
        _check_history(hist, [c for c in columns if c != outcome], outcome)
        base = hist.loc[:, columns]
        predictions: List[float] = []
        for step in range(horizon):
            part = rows.iloc[: step + 1].copy()
            # The current row's outcome is a placeholder: step_naomit would drop a NaN
            # there and the "last" prediction would be the previous step's. A lag step
            # reads only earlier rows, so the placeholder never reaches this row's lag.
            carry = predictions[-1] if predictions else float(hist[outcome].iloc[-1])
            part[outcome] = [*predictions, carry]
            frame = pd.concat([base, part], ignore_index=True)
            predictions.append(predict_last(fit, frame))
        predicted = pd.DataFrame({".pred": predictions})
        return PathScore(score_horizon(predicted, reduce=reduce), predicted)

    setattr(score_fn, "rolled_columns", frozenset())
    return score_fn


def _reject_unknown_levers(levers: Optional[Sequence[str]], known: Optional[frozenset]) -> None:
    """A lever the recipe was not prepared on cannot move the prediction: refuse it.

    Writing it into the scored rows would be dropped by the recipe, so the search would
    see a flat objective and return an arbitrary point with no error.
    """
    if not levers or known is None:
        return
    unknown = [c for c in levers if c not in known]
    if unknown:
        raise ValueError(
            f"decision variables {unknown} are not columns the fit's recipe was prepared on, "
            "so changing them cannot change the prediction"
        )


def _training_columns(fit: Any) -> Optional[frozenset]:
    """Raw columns the recipe was prepared on, or ``None`` when the fit does not expose them.

    Columns of ``new_data`` outside this set (for example constraint helper columns) are
    unknown to the recipe, so they are neither required of ``history`` nor scored.
    """
    template = getattr(getattr(fit, "pre", None), "template", None)
    if isinstance(template, pd.DataFrame):
        return frozenset(str(c) for c in template.columns)
    return None


def _is_outcome_lag(column: Any, outcome: str) -> bool:
    match = _LAG_NAME.match(str(column))
    return match is not None and match.group("root") == outcome


def _check_history(history: pd.DataFrame, required: Sequence[str], outcome: str) -> None:
    missing = [c for c in [outcome, *required] if c not in history.columns]
    if missing:
        raise ValueError(
            f"history is missing columns {sorted(set(missing))}; it needs the outcome "
            f"{outcome!r} and every raw predictor column that new_data carries."
        )


def _named_lag_columns(template: pd.DataFrame, outcome: Optional[str]) -> Dict[int, List[str]]:
    """Template columns named ``<outcome>_lag_<n>``, keyed by lag length."""
    if outcome is None:
        return {}
    found: Dict[int, List[str]] = {}
    for column in template.columns:
        match = _LAG_NAME.match(str(column))
        if match is None or match.group("root") != outcome:
            continue
        found.setdefault(int(match.group("n")), []).append(str(column))
    return found


def _initial_lags(template: pd.DataFrame, lags: Dict[int, List[str]]) -> Dict[int, Any]:
    """Lag values already stored on the first row of ``new_data``."""
    state: Dict[int, Any] = {}
    first = template.iloc[0]
    for lag_n, columns in lags.items():
        state[lag_n] = first[columns[0]]
    return state


def _advance_lags(state: Dict[int, Any], prediction: float) -> None:
    """Shift lags forward: lag ``k`` takes lag ``k - 1``, and lag 1 takes ``prediction``."""
    for lag_n in sorted(state, reverse=True):
        previous = lag_n - 1
        if previous in state:
            state[lag_n] = state[previous]
    if 1 in state:
        state[1] = prediction


def _inferred_levers(
    path: pd.DataFrame, outcome: Optional[str], lags: Dict[int, List[str]]
) -> List[str]:
    """Path columns that are searchable. Outcome lags and the outcome are history."""
    lag_names = {column for columns in lags.values() for column in columns}
    levers: List[str] = []
    for column in path.columns:
        text = str(column)
        if text in lag_names or text == outcome:
            continue
        levers.append(text)
    return levers


def _row_dict(template: pd.DataFrame, step: int) -> Dict[str, Any]:
    raw = template.iloc[step].to_dict()
    return {str(key): raw[key] for key in raw}
