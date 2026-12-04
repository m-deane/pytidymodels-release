"""
Functional analysis entry points for backtest results.

``vintage_drift``, ``forecast_horizon`` and ``revision_magnitude`` delegate to the
``BacktestResults.analyze_*`` methods and return long ``metric`` / ``value`` frames.
Import them from this package: ``from py_backtest.analysis import vintage_drift``.
"""

from .functions import forecast_horizon, revision_magnitude, vintage_drift

__all__ = ["vintage_drift", "forecast_horizon", "revision_magnitude"]
