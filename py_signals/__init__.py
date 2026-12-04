"""
py_signals: Assess divergence between fundamental fair values and forward curves.

The Core Question: "Is this divergence tradeable, and when should I trade it?"

Point-in-time (PIT) conventions
-------------------------------
Look-ahead is prevented at three layers (``data_vintage``, ``model_vintage`` and
``forecast_timestamp`` must not be later than ``observation_date``), and a
point-in-time *view* of an aligned panel can be taken in more than one way:

* ``panel.as_of(d)`` returns a new panel holding only rows observed on or before
  ``d``. The panel-taking analysis functions (``validate_signal``,
  ``optimal_timing``, ``posterior_convergence_probability`` and the other
  functions in ``py_signals.analysis`` whose first argument is ``panel``) analyse
  the panel they are handed, so pass them an already-filtered panel.
* Those functions also take a keyword-only ``as_of=`` argument:
  ``f(panel, as_of=d)`` is the same as ``f(panel.as_of(d))`` and ``as_of=None``
  changes nothing.
* ``assess_signal(panel, target_period, as_of=d)`` and ``SignalAssessor`` are a
  separate point-in-time entry point: they score one target period as seen on
  ``d``.
* ``split_as_of_dates(panel)`` cuts the distinct as-of dates into a tuning slice
  and a holdout, for the trade simulator.

A panel with more than one value in ``group`` is scored inside each series by
``z_score``, ``percentile_rank``, ``deseasonalize``, ``seasonal_metrics``,
``seasonal_z_score``, ``half_life_by_target``, ``signal_rank_autocorrelation``
and ``signal_divergence_autocorrelation``. Functions that reduce the panel to
one series (``test_cointegration``, ``test_stability``, ``walk_forward_test``,
``convergence_by_quantile``, ``detect_regime_breaks``, and ``as_cohorts``)
raise ``ConfigurationError`` and name the groups. One group, or no ``group``
column, is unchanged.

``panel.as_of`` is therefore one convention among several, not the only one.
"""

import sys as _sys

if _sys.version_info < (3, 10):
    raise ImportError("py_signals requires Python 3.10+")


# Single source of truth for the package version. pyproject.toml reads this
# value dynamically via [tool.hatch.version], so bump it here only.
__version__ = "0.7.0"

from py_signals.assessment.signal_assessor import (
    AssessmentResult,
    Confidence,
    Recommendation,
    SignalAssessor,
    TradeAction,
    assess_signal,
    assess_signal_evolution,
)
from py_signals.analysis.trading import (
    TradeResult,
    default_trade_params,
    random_entry_baseline,
    simulate_trades,
    split_as_of_dates,
)
from py_signals.core.alignment import align
from py_signals.core.cohort import Cohort, CohortCollection
from py_signals.core.divergence_panel import DivergencePanel
from py_signals.core.forward_curve import ForwardCurve
from py_signals.core.settlements import Settlements
from py_signals.core.vintaged_forecast import VintagedForecast
from py_signals.exceptions import (
    AlignmentError,
    ConfigurationError,
    InsufficientDataError,
    TidySignalsError,
    VintageIntegrityError,
)

__all__ = [
    # Core classes
    "VintagedForecast",
    "ForwardCurve",
    "Settlements",
    "DivergencePanel",
    "Cohort",
    "CohortCollection",
    # Functions
    "align",
    "simulate_trades",
    "default_trade_params",
    "random_entry_baseline",
    "split_as_of_dates",
    "TradeResult",
    "assess_signal",
    "assess_signal_evolution",
    "AssessmentResult",
    "SignalAssessor",
    "Recommendation",
    "Confidence",
    "TradeAction",
    # Exceptions
    "TidySignalsError",
    "VintageIntegrityError",
    "AlignmentError",
    "InsufficientDataError",
    "ConfigurationError",
]
