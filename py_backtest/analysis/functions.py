"""Functional, tidy-shaped entry points for ``BacktestResults`` analysis methods.

Each function delegates to the matching ``BacktestResults.analyze_*`` method and
reshapes the wide frame it returns into the long ``metric`` / ``value`` layout used
by the other result readers. The functions hold no drift, horizon or revision
arithmetic of their own, so the methods stay the single source of truth.
"""

from typing import List, Optional, Union

import pandas as pd

_REVISION_STATS = [
    "first_value",
    "final_value",
    "revision",
    "revision_pct",
    "n_revisions",
    "revision_std",
]


def _require_method(results, method: str) -> None:
    """Raise TypeError when ``results`` does not provide ``method``."""
    if not callable(getattr(results, method, None)):
        raise TypeError(
            f"results must be a backtest results object with a {method}() method, "
            f"got {type(results).__name__}"
        )


def vintage_drift(results, metric: str = "rmse") -> pd.DataFrame:
    """Vintage drift of a metric as a long ``metric`` / ``value`` frame.

    Delegates to ``results.analyze_vintage_drift(metric)`` and melts its
    ``metric_value``, ``drift_from_start`` and ``drift_pct`` columns.

    Parameters
    ----------
    results : BacktestResults
        Result of ``WorkflowSet.fit_backtests``.
    metric : str, default "rmse"
        Metric to analyse, passed to ``analyze_vintage_drift``.

    Returns
    -------
    pandas.DataFrame
        Columns ``wflow_id``, ``vintage_date``, ``metric``, ``value``. ``metric`` takes
        the values ``"<metric>"``, ``"<metric>_drift_from_start"`` and
        ``"<metric>_drift_pct"``.

    Raises
    ------
    TypeError
        If ``results`` has no ``analyze_vintage_drift`` method.
    ValueError
        Propagated from ``analyze_vintage_drift`` when the metric is absent.
    """
    _require_method(results, "analyze_vintage_drift")
    wide = results.analyze_vintage_drift(metric)
    names = {
        "metric_value": metric,
        "drift_from_start": f"{metric}_drift_from_start",
        "drift_pct": f"{metric}_drift_pct",
    }
    long = wide.melt(
        id_vars=["wflow_id", "vintage_date"],
        value_vars=list(names),
        var_name="metric",
        value_name="value",
    )
    long["metric"] = long["metric"].map(names)
    return long.sort_values(["wflow_id", "vintage_date"], kind="stable").reset_index(drop=True)


def forecast_horizon(results, metric: str = "rmse") -> pd.DataFrame:
    """Fold-level forecast-horizon performance as a long ``metric`` / ``value`` frame.

    Delegates to ``results.analyze_forecast_horizon(metric)``.

    Parameters
    ----------
    results : BacktestResults
        Result of ``WorkflowSet.fit_backtests``.
    metric : str, default "rmse"
        Metric to analyse, passed to ``analyze_forecast_horizon``.

    Returns
    -------
    pandas.DataFrame
        Columns ``wflow_id``, ``horizon``, ``n_folds``, ``metric``, ``value``, where
        ``metric`` equals the requested metric name and ``value`` is its mean across the
        folds sharing that horizon.

    Raises
    ------
    TypeError
        If ``results`` has no ``analyze_forecast_horizon`` method.
    ValueError
        Propagated from ``analyze_forecast_horizon`` when the metric is absent.
    """
    _require_method(results, "analyze_forecast_horizon")
    wide = results.analyze_forecast_horizon(metric)
    return wide.melt(
        id_vars=["wflow_id", "horizon", "n_folds"],
        value_vars=[metric],
        var_name="metric",
        value_name="value",
    )


def revision_magnitude(
    results,
    vintage_data: pd.DataFrame,
    *,
    as_of_col: str = "as_of_date",
    date_column: Optional[str] = None,
    value_cols: Optional[List[str]] = None,
    group_col: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """Data-revision statistics as a long ``metric`` / ``value`` frame.

    Delegates to ``results.analyze_revision_magnitude(...)`` and melts its statistic
    columns.

    Parameters
    ----------
    results : BacktestResults
        Result of ``WorkflowSet.fit_backtests``.
    vintage_data : pandas.DataFrame
        Original vintage frame with several as-of dates per observation date.
    as_of_col : str, default "as_of_date"
        Vintage date column in ``vintage_data``.
    date_column : str, optional
        Observation date column (``analyze_revision_magnitude`` defaults to ``"date"``).
    value_cols : list of str, optional
        Numeric columns to analyse (default: all numeric columns except date, as-of and
        group columns).
    group_col : str or list of str, optional
        Panel identifier column(s); the result then leads with them.

    Returns
    -------
    pandas.DataFrame
        Columns ``[<group cols>,] date, column, metric, value``. ``metric`` takes the
        values ``first_value``, ``final_value``, ``revision``, ``revision_pct``,
        ``n_revisions`` and ``revision_std``.

    Raises
    ------
    TypeError
        If ``results`` has no ``analyze_revision_magnitude`` method.
    """
    _require_method(results, "analyze_revision_magnitude")
    wide = results.analyze_revision_magnitude(
        vintage_data=vintage_data,
        as_of_col=as_of_col,
        date_column=date_column,
        value_cols=value_cols,
        group_col=group_col,
    )
    id_vars = [c for c in wide.columns if c not in _REVISION_STATS]
    return wide.melt(
        id_vars=id_vars, value_vars=_REVISION_STATS, var_name="metric", value_name="value"
    )
