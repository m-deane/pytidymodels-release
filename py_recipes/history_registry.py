"""
Single source of truth for history-dependent recipe steps.

A step is history-dependent when the baked value of a row reads earlier rows
(lags, rolling windows, differences, run lengths, forward fills, ...). Three
consumers need the same answer and used to keep three drifting lists:

* ``py_sensitivity.ts_utils.required_history_buffer`` (how many rows to prepend),
* ``py_sensitivity.preprocess`` (which baked columns are history-dependent),
* ``py_workflows.history_bake.recipe_needs_history`` (whether to prepend rows).

Steps are matched by class name, not by importing the class, so optional step
modules are never imported. The canonical key is the class name without a
``Prepared`` and a ``Step`` prefix, lower-cased: ``PreparedStepLag`` and
``StepLag`` both map to ``"lag"``, and ``StepStationary`` (a step that is its
own prepared form) maps to ``"stationary"``.

This module imports nothing from ``py_sensitivity`` or ``py_workflows``, so
both can depend on it without an import cycle.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, NamedTuple


class HistoryNeed(NamedTuple):
    """Earlier rows a step reads.

    ``rows`` is the number of preceding rows needed. ``unbounded`` marks steps
    whose value depends on every earlier row (cumulative or run-length
    statistics); for those ``rows`` is only the minimum and the whole history
    must be supplied for the baked value to be reproducible.
    """

    rows: int
    unbounded: bool = False


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _max_of(values: Any) -> int:
    """Largest int in a scalar-or-iterable, 0 when empty."""
    if values is None:
        return 0
    if isinstance(values, (int, float)):
        return _int(values)
    return max((_int(v) for v in values), default=0)


def _max_of_mapping(mapping: Any) -> int:
    best = 0
    for lags in (mapping or {}).values():
        best = max(best, _max_of(lags))
    return best


def _window_past(window: Any, centered: bool) -> int:
    """Earlier rows a (trailing or centred) window of ``window`` rows reads."""
    w = _int(window)
    if w <= 0:
        return 0
    return w // 2 if centered else w - 1


# --------------------------------------------------------------------- #
# Per-step history length. Each takes the prepared step.                #
# --------------------------------------------------------------------- #


def _lag(step: Any) -> HistoryNeed:
    return HistoryNeed(_max_of(getattr(step, "lags", None)))


def _lag_auto(step: Any) -> HistoryNeed:
    return HistoryNeed(_max_of_mapping(getattr(step, "selected_lags", None)))


def _best_lag(step: Any) -> HistoryNeed:
    return HistoryNeed(_max_of_mapping(getattr(step, "_best_lags", None)))


def _lead(step: Any) -> HistoryNeed:
    return HistoryNeed(_max_of(getattr(step, "leads", None)))


def _rolling(step: Any) -> HistoryNeed:
    return HistoryNeed(_max_of(getattr(step, "windows", None)))


def _ewm(step: Any) -> HistoryNeed:
    # PreparedStepEwm stores a scalar ``span``. Warm-up proxy, not exact.
    return HistoryNeed(_int(getattr(step, "span", 0)))


def _expanding(step: Any) -> HistoryNeed:
    return HistoryNeed(max(_int(getattr(step, "min_periods", 1), 1), 1), True)


def _diff(step: Any) -> HistoryNeed:
    lag = _int(getattr(step, "lag", 1), 1) or 1
    differences = _int(getattr(step, "differences", 1), 1) or 1
    return HistoryNeed(lag * differences)


def _pct_change(step: Any) -> HistoryNeed:
    periods = getattr(step, "periods", 1)
    return HistoryNeed(_max_of(periods) if periods else 1)


def _stationary(step: Any) -> HistoryNeed:
    if getattr(step, "skip", False):
        return HistoryNeed(0)
    orders = getattr(step, "_diff_orders", None) or {}
    applied = getattr(step, "_seasonal_diff_applied", None) or {}
    period = _int(getattr(step, "seasonal_period", 0))
    best = 0
    for col, order in orders.items():
        n = _int(order)
        if applied.get(col, False) and period:
            n += period
        best = max(best, n)
    return HistoryNeed(best)


def _fractional_diff(step: Any) -> HistoryNeed:
    window = getattr(step, "window", None)
    if window is None:
        return HistoryNeed(1, True)
    return HistoryNeed(_int(window))


def _volatility_ewm(step: Any) -> HistoryNeed:
    extra = 1 if getattr(step, "use_returns", False) else 0
    return HistoryNeed(_int(getattr(step, "span", 0)) + extra)


def _cumcount_sign(step: Any) -> HistoryNeed:
    return HistoryNeed(1, True)


def _windowed_centered(step: Any) -> HistoryNeed:
    return HistoryNeed(
        _window_past(getattr(step, "window", 0), bool(getattr(step, "center", False)))
    )


def _impute_locf(step: Any) -> HistoryNeed:
    if getattr(step, "direction", "forward") == "backward":
        return HistoryNeed(0)
    max_gap = getattr(step, "max_gap", None)
    if max_gap is None:
        return HistoryNeed(1, True)
    return HistoryNeed(max(_int(max_gap), 1))


def _permutation_entropy(step: Any) -> HistoryNeed:
    window = getattr(step, "window", None)
    if window is None:
        return HistoryNeed(max(_int(getattr(step, "order", 1), 1), 1), True)
    return HistoryNeed(_int(window))


def _oscillators(step: Any) -> HistoryNeed:
    best = _max_of(getattr(step, "rsi_periods", None))
    if getattr(step, "macd", False):
        best = max(
            best,
            _int(getattr(step, "macd_slow", 0)) + _int(getattr(step, "macd_signal", 0)),
        )
    if getattr(step, "stochastic", False):
        best = max(
            best,
            _int(getattr(step, "stoch_period", 0)) + _int(getattr(step, "stoch_smooth_k", 0)),
        )
    return HistoryNeed(best)


def _risk(step: Any) -> HistoryNeed:
    rows = _int(getattr(step, "hurst_window", 0)) if getattr(step, "hurst", False) else 0
    if getattr(step, "drawdown", False):
        return HistoryNeed(max(rows, 1), True)
    return HistoryNeed(rows)


def _trend(step: Any) -> HistoryNeed:
    if not getattr(step, "adx", False):
        return HistoryNeed(0)
    return HistoryNeed(2 * _max_of(getattr(step, "adx_periods", None)))


def _volatility(step: Any) -> HistoryNeed:
    best = 0
    if getattr(step, "atr", False):
        best = _max_of(getattr(step, "atr_periods", None)) + 1
    if getattr(step, "bbands", False):
        best = max(best, _int(getattr(step, "bbands_period", 0)))
    return HistoryNeed(best)


HISTORY_STEP_REGISTRY: Dict[str, Callable[[Any], HistoryNeed]] = {
    "lag": _lag,
    "lagauto": _lag_auto,
    "bestlag": _best_lag,
    "lead": _lead,
    "rolling": _rolling,
    "ewm": _ewm,
    "expanding": _expanding,
    "diff": _diff,
    "pctchange": _pct_change,
    "stationary": _stationary,
    "fractionaldiff": _fractional_diff,
    "volatilityewm": _volatility_ewm,
    "cumcountsign": _cumcount_sign,
    "hampel": _windowed_centered,
    "imputeroll": _windowed_centered,
    "imputelocf": _impute_locf,
    "permutationentropy": _permutation_entropy,
    "oscillators": _oscillators,
    "risk": _risk,
    "trend": _trend,
    "volatility": _volatility,
}

HISTORY_STEP_NAMES = frozenset(HISTORY_STEP_REGISTRY)


def canonical_step_name(step_or_name: Any) -> str:
    """Registry key for a step instance, class or class name."""
    if isinstance(step_or_name, str):
        name = step_or_name
    elif isinstance(step_or_name, type):
        name = step_or_name.__name__
    else:
        name = type(step_or_name).__name__
    name = name.replace("_", "")
    if name.startswith("Prepared"):
        name = name[len("Prepared") :]
    if name.startswith("Step"):
        name = name[len("Step") :]
    return name.lower()


def is_history_step(step_or_name: Any) -> bool:
    """True when the step reads earlier rows."""
    return canonical_step_name(step_or_name) in HISTORY_STEP_REGISTRY


def step_history_need(step: Any) -> HistoryNeed:
    """History a prepared step needs; ``HistoryNeed(0)`` for any other step."""
    fn = HISTORY_STEP_REGISTRY.get(canonical_step_name(step))
    return fn(step) if fn is not None else HistoryNeed(0)


def history_need(steps: Iterable[Any]) -> HistoryNeed:
    """Combined need of a prepared recipe: max rows, unbounded if any step is."""
    rows, unbounded = 0, False
    for step in steps:
        need = step_history_need(step)
        rows = max(rows, need.rows)
        unbounded = unbounded or need.unbounded
    return HistoryNeed(rows, unbounded)
