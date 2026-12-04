"""Strategy-return metrics ported from QS-Omega Strategy Lab.

Source: ``m-deane/qs-omega`` ``main/strategy_lab/metrics.py`` at
``7350089cd82f9da3490eb61881c696f9ee5112c6``. The function bodies below match
that file. A Strategy Lab caller can import them and get the same floats:

    from py_yardstick.strategy_metrics import (
        sharpe, sortino, calmar, deflated_sharpe_from_returns, compute_pbo,
    )

These are not truth/estimate forecast metrics. Sharpe, Sortino, and the
deflated Sharpe take a daily-returns series; Calmar takes an equity curve.
``metric_set`` and ``tune_*`` should use :func:`py_yardstick.metrics.rank_ic`
for a Spearman objective. Directions are registered here so ``py_tune`` and
``WorkflowSet.rank_results`` rank the names the same way when a results table
uses them.

Keeping the formulas only inside Strategy Lab would leave one copy next to
the backtest that produces the returns. They are registered here anyway so
that copy can live in yardstick and Strategy Lab can call it.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .directions import register_metric_direction

TRADING_DAYS = 252

__all__ = [
    "TRADING_DAYS",
    "to_returns",
    "cagr",
    "sharpe",
    "sortino",
    "drawdown_series",
    "max_drawdown",
    "calmar",
    "deflated_sharpe_ratio",
    "deflated_sharpe_from_returns",
    "compute_pbo",
]


def to_returns(equity: pd.Series) -> pd.Series:
    """Daily simple returns from an equity curve."""
    return equity.pct_change().dropna()


def cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate of an equity curve."""
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return float("nan")
    n_years = len(equity) / periods_per_year
    if n_years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0)


def sharpe(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio (``rf`` is an annual rate).

    Returns a float, matching Strategy Lab. ``returns`` is a daily simple-return
    series, not a forecast truth/estimate pair.
    """
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    excess = returns - rf / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sortino ratio (downside deviation in the denominator).

    Returns a float, matching Strategy Lab.
    """
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    excess = returns - rf / periods_per_year
    downside = excess[excess < 0].std(ddof=1)
    if downside == 0 or np.isnan(downside):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Drawdown at each point of an equity curve (negative or zero)."""
    equity = equity.dropna()
    if equity.empty:
        return pd.Series(dtype=float)
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    """Most negative drawdown of an equity curve."""
    dd = drawdown_series(equity)
    return float(dd.min()) if not dd.empty else float("nan")


def calmar(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Calmar ratio: CAGR divided by the absolute max drawdown.

    ``equity`` is a level series, not a return series. Returns a float,
    matching Strategy Lab.
    """
    mdd = abs(max_drawdown(equity))
    g = cagr(equity, periods_per_year)
    if mdd == 0 or np.isnan(mdd) or np.isnan(g):
        return float("nan")
    return float(g / mdd)


def deflated_sharpe_ratio(
    observed_sharpe_pp: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
    sr_benchmark: float = 0.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    All Sharpe quantities are **per-period** (mean/std of the period returns — NOT
    annualised); mixing scales inflates the z-score. Returns the probability that the
    observed Sharpe exceeds the benchmark expected from ``n_trials`` random trials.
    """
    if n_trials < 1 or n_obs < 10:
        return float("nan")

    se_sr = np.sqrt(
        (1 - skew * observed_sharpe_pp + ((kurt - 1) / 4) * observed_sharpe_pp**2) / (n_obs - 1)
    )
    if not np.isfinite(se_sr) or se_sr <= 0:
        return float("nan")

    if sr_benchmark == 0 and n_trials > 1:
        euler = 0.5772156649
        emax_z = np.sqrt(2 * np.log(n_trials)) - (
            (euler + np.log(np.pi / 2)) / (2 * np.sqrt(2 * np.log(n_trials)))
        )
        sr_star = se_sr * emax_z
    else:
        sr_star = sr_benchmark

    z = (observed_sharpe_pp - sr_star) / se_sr
    return float(norm.cdf(z))


def deflated_sharpe_from_returns(returns: pd.Series, n_trials: int) -> float:
    """DSR from a daily-returns series. Returns a float, matching Strategy Lab.

    The per-period Sharpe uses the population standard deviation (``ddof=0``),
    and kurtosis is converted from pandas' excess kurtosis to the raw fourth
    moment (``+ 3``). Both match Strategy Lab.
    """
    r = returns.dropna().values
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    pp_sharpe = r.mean() / r.std()
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurtosis() + 3.0)  # scipy/pandas kurtosis is excess
    return deflated_sharpe_ratio(pp_sharpe, n_trials, len(r), skew, kurt)


def compute_pbo(
    returns_by_strategy: dict[str, pd.Series],
    n_folds: int = 6,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Probability of Backtest Overfitting across a set of candidate strategies.

    ``returns_by_strategy`` maps strategy name -> daily-returns series. Splits the common
    date range into ``n_folds`` blocks, evaluates every C(n_folds, n_folds/2) in-sample /
    out-of-sample partition, and returns the fraction of partitions where the IS-best
    strategy ranks below the OOS median. NaN if fewer than two strategies / too little data.

    ``periods_per_year`` is part of the Strategy Lab signature. The ratio below
    is a per-period Sharpe, so the annualisation factor is not applied.
    """
    strategies = list(returns_by_strategy.keys())
    if len(strategies) < 2:
        return float("nan")

    mat = pd.DataFrame(returns_by_strategy).dropna()
    n = len(mat)
    if n < n_folds * 20:
        return float("nan")

    fold_size = n // n_folds
    folds = [
        list(range(i * fold_size, (i + 1) * fold_size if i < n_folds - 1 else n))
        for i in range(n_folds)
    ]
    half = n_folds // 2
    lambdas = []
    for is_folds in combinations(range(n_folds), half):
        oos_folds = [i for i in range(n_folds) if i not in is_folds]
        is_idx = [i for f in is_folds for i in folds[f]]
        oos_idx = [i for f in oos_folds for i in folds[f]]

        is_data, oos_data = mat.iloc[is_idx], mat.iloc[oos_idx]
        is_sharpe = is_data.mean() / is_data.std(ddof=1).replace(0, np.nan)
        oos_sharpe = oos_data.mean() / oos_data.std(ddof=1).replace(0, np.nan)
        if is_sharpe.isna().all() or oos_sharpe.isna().all():
            continue

        best_is = is_sharpe.idxmax()
        oos_rank = oos_sharpe.rank(ascending=False)
        lambdas.append(oos_rank[best_is] / len(strategies))

    if not lambdas:
        return float("nan")
    return float(np.mean([lam > 0.5 for lam in lambdas]))


# Higher Sharpe, Sortino, Calmar, and deflated Sharpe are better. PBO is the
# fraction of splits where the in-sample winner fails out of sample, so lower
# is better. ``dsr`` is the summary-dict key Strategy Lab stores; the function
# that computes it is :func:`deflated_sharpe_from_returns`.
register_metric_direction("sharpe", "maximize")
register_metric_direction("sortino", "maximize")
register_metric_direction("calmar", "maximize")
register_metric_direction("deflated_sharpe", "maximize")
register_metric_direction("dsr", "maximize")
register_metric_direction("pbo", "minimize")

sharpe.direction = "maximize"
sortino.direction = "maximize"
calmar.direction = "maximize"
deflated_sharpe_ratio.direction = "maximize"
deflated_sharpe_from_returns.direction = "maximize"
compute_pbo.direction = "minimize"
