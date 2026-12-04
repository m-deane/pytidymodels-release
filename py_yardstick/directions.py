"""Shared metric-direction registry.

py_tune and py_workflowsets used to resolve "is higher better?" independently:
py_tune minimised unknown metric names, while ``WorkflowSet.rank_results``
maximised them, so a custom metric (a hit rate, an information coefficient)
was ranked in opposite orders by the two paths. py_backtest, py_tune and
py_workflowsets now all resolve direction through ``resolve_metric_direction``:
the registry, then a metric function's ``.direction`` attribute, then
``BUILTIN_METRIC_DIRECTIONS``. An unknown name is minimised with a ``UserWarning``.

Target-valued metrics (``TARGET_VALUED_METRICS``: ``me``/``bias``/``tracking_signal``
best at 0, ``durbin_watson`` best at 2, ``interval_coverage`` best at the nominal
level) have no "larger is better" or "smaller is better" order, so ranking by
them raises ``ValueError`` unless a direction is registered explicitly.

Diagnostic tests (``DIAGNOSTIC_METRICS``: ``runs_test``, ``ljung_box``,
``shapiro_wilk``, ``adf_test`` and their ``*_stat``/``*_p`` output rows) report
a test statistic and a p-value, not a score, so ranking by them also raises
``ValueError`` unless a direction is registered explicitly.
"""

import warnings
from types import MappingProxyType
from typing import Dict, Mapping, Optional

_DIRECTIONS: Dict[str, str] = {}

_BUILTIN_MINIMIZE = (
    "rmse mae mape smape mse log_loss brier_score crps pinball_loss rse mase rmsse "
    "mdae rmsle pinball quantile_loss deviance aic bic hqic wape interval_width "
    "winkler_score quantile_score expected_calibration_error newsvendor_cost rec_aoc rroc_aoc"
).split()
_BUILTIN_MAXIMIZE = (
    "r_squared rsq rsq_trad r2 adj_r_squared adjusted_r_squared accuracy precision recall "
    "f1 f_meas specificity balanced_accuracy bal_accuracy mcc auc_roc roc_auc "
    "directional_accuracy mda gini pr_auc auprc"
).split()

# Metrics whose best value is a target, not an extreme. Value = the target
# (``None`` when it depends on the call, e.g. nominal interval coverage).
TARGET_VALUED_METRICS: Mapping[str, Optional[float]] = MappingProxyType(
    {
        "me": 0.0,
        "bias": 0.0,
        "tracking_signal": 0.0,
        "durbin_watson": 2.0,
        "interval_coverage": None,
    }
)

# Diagnostic tests: each returns a test statistic and a p-value, not a score,
# so neither "larger is better" nor "smaller is better" ranks by them.
DIAGNOSTIC_METRICS: frozenset = frozenset(
    {
        "runs_test",
        "runs_test_stat",
        "runs_test_p",
        "ljung_box",
        "ljung_box_stat",
        "ljung_box_p",
        "shapiro_wilk",
        "shapiro_wilk_stat",
        "shapiro_wilk_p",
        "adf_test",
        "adf_stat",
        "adf_p",
    }
)

# Union of the lists py_tune and py_workflowsets used to keep separately.
BUILTIN_METRIC_DIRECTIONS: Mapping[str, str] = MappingProxyType(
    {
        **{n: "minimize" for n in _BUILTIN_MINIMIZE},
        **{n: "maximize" for n in _BUILTIN_MAXIMIZE},
    }
)


def register_metric_direction(name: str, direction: str) -> None:
    """Declare whether a metric is better when larger or smaller.

    Args:
        name: Metric name as it appears in the ``metric`` column (case-insensitive).
        direction: ``"maximize"`` or ``"minimize"``.
    """
    if direction not in ("maximize", "minimize"):
        raise ValueError(f"direction must be 'maximize' or 'minimize', got {direction!r}")
    _DIRECTIONS[name.lower()] = direction


def get_metric_direction(name: str) -> Optional[str]:
    """Return ``"maximize"``, ``"minimize"``, or ``None`` if not registered."""
    return _DIRECTIONS.get(name.lower())


def _attribute_direction(key: str) -> Optional[str]:
    """Read ``.direction`` from the same-named function in the yardstick modules."""
    for module_name in ("metrics", "strategy_metrics"):
        try:
            import importlib

            module = importlib.import_module(f"py_yardstick.{module_name}")
            direction = getattr(getattr(module, key, None), "direction", None)
        except (ImportError, AttributeError):
            continue
        if direction in ("maximize", "minimize"):
            return direction
    return None


def resolve_metric_direction(name: str, *, stacklevel: int = 2) -> str:
    """Return ``"maximize"`` or ``"minimize"`` for a metric name.

    Resolution order (name is lower-cased for the registry and table):

    1. Registry (``register_metric_direction``).
    2. ``.direction`` attribute on the same-named function in ``py_yardstick.metrics``
       or ``py_yardstick.strategy_metrics``.
    3. ``BUILTIN_METRIC_DIRECTIONS``.
    4. Unknown: ``"minimize"`` with a ``UserWarning`` on every call.

    ``stacklevel`` is passed to ``warnings.warn`` so wrappers can point the
    unknown-name warning at their caller's code rather than at the wrapper.

    Raises:
        ValueError: ``name`` is in ``TARGET_VALUED_METRICS`` or ``DIAGNOSTIC_METRICS``
            and has no registered direction (neither minimising nor maximising
            ranks it correctly).
    """
    key = name.lower()
    direction = _DIRECTIONS.get(key) or _attribute_direction(key)
    if direction is None and key in TARGET_VALUED_METRICS:
        target = TARGET_VALUED_METRICS[key]
        best = "the nominal coverage level" if target is None else repr(target)
        raise ValueError(
            f"{name!r} is best when closest to {best}, not when largest or smallest, "
            "so it cannot rank candidates. Rank by a loss (e.g. winkler_score for "
            "intervals, mae for bias) or call register_metric_direction() to opt in."
        )
    if direction is None and key in DIAGNOSTIC_METRICS:
        raise ValueError(
            f"{name!r} is a diagnostic test (a test statistic and a p-value), not a "
            "score, so it cannot rank candidates. Report it alongside a loss such as "
            "rmse, or call register_metric_direction() to opt in."
        )
    if direction is None:
        direction = BUILTIN_METRIC_DIRECTIONS.get(key)
    if direction is None:
        warnings.warn(
            f"Unknown metric direction for {name!r}; defaulting to 'minimize'. "
            "Call register_metric_direction(name, direction) to declare it.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return "minimize"
    return direction
