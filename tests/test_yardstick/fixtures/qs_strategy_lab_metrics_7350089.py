"""Performance, risk, and robustness metrics — single source of truth.

Every metric the Strategy Lab reports (UI, CLI, artifacts) is computed here, so the
numbers shown in the Compare page, printed by the CLI, and stored in a ``BacktestResult``
are identical by construction. Formulas match the canonical implementations used across
the library's end-to-end lifecycle (``main/e2e_parts``) and the existing data-viewer pages
(``viewer_pages/comparison.py``, ``backtest_viewer.py``):

  * CAGR / Sharpe / Sortino / Calmar / max-drawdown / volatility / turnover
  * Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
  * Probability of Backtest Overfitting (Bailey et al., 2017 — combinatorial)

All ratio functions take a **daily-returns** ``pd.Series`` unless noted, and annualise with
``periods_per_year`` (252 trading days by default).
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Core return/risk metrics
# --------------------------------------------------------------------------- #
def to_returns(equity: pd.Series) -> pd.Series:
    """Daily simple returns from an equity curve."""
    return equity.pct_change().dropna()


def total_return(equity: pd.Series) -> float:
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] == 0:
        return float("nan")
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    equity = equity.dropna()
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return float("nan")
    n_years = len(equity) / periods_per_year
    if n_years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0)


def annual_volatility(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio (rf is an annual rate)."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    excess = returns - rf / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, rf: float = 0.0, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised Sortino ratio (downside deviation in the denominator)."""
    returns = returns.dropna()
    if returns.empty:
        return float("nan")
    excess = returns - rf / periods_per_year
    downside = excess[excess < 0].std(ddof=1)
    if downside == 0 or np.isnan(downside):
        return float("nan")
    return float(excess.mean() / downside * np.sqrt(periods_per_year))


def drawdown_series(equity: pd.Series) -> pd.Series:
    equity = equity.dropna()
    if equity.empty:
        return pd.Series(dtype=float)
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(dd.min()) if not dd.empty else float("nan")


def calmar(equity: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    mdd = abs(max_drawdown(equity))
    g = cagr(equity, periods_per_year)
    if mdd == 0 or np.isnan(mdd) or np.isnan(g):
        return float("nan")
    return float(g / mdd)


def rolling_sharpe(returns: pd.Series, window: int = 63,
                   periods_per_year: int = TRADING_DAYS) -> pd.Series:
    """Rolling annualised Sharpe (default ~3-month window)."""
    returns = returns.dropna()
    if returns.empty:
        return pd.Series(dtype=float)
    mean = returns.rolling(window).mean()
    sd = returns.rolling(window).std(ddof=1)
    return (mean / sd.replace(0, np.nan)) * np.sqrt(periods_per_year)


def average_turnover(weights: pd.DataFrame) -> float:
    """Mean one-sided turnover across rebalances.

    ``weights`` is a rebalance-date-indexed frame (rows=dates, cols=symbols). Turnover at
    rebalance t is ``0.5 * sum |w_t - w_{t-1}|``; the mean over all rebalances is returned.
    """
    if weights is None or weights.empty or len(weights) < 2:
        return float("nan")
    w = weights.fillna(0.0)
    diffs = w.diff().abs().sum(axis=1) * 0.5
    return float(diffs.iloc[1:].mean())


# --------------------------------------------------------------------------- #
# Robustness — Deflated Sharpe Ratio & Probability of Backtest Overfitting
# --------------------------------------------------------------------------- #
def deflated_sharpe_ratio(observed_sharpe_pp: float, n_trials: int, n_obs: int,
                          skew: float = 0.0, kurt: float = 3.0,
                          sr_benchmark: float = 0.0) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    All Sharpe quantities are **per-period** (mean/std of the period returns — NOT
    annualised); mixing scales inflates the z-score. Returns the probability that the
    observed Sharpe exceeds the benchmark expected from ``n_trials`` random trials.
    """
    if n_trials < 1 or n_obs < 10:
        return float("nan")

    se_sr = np.sqrt(
        (1 - skew * observed_sharpe_pp + ((kurt - 1) / 4) * observed_sharpe_pp ** 2)
        / (n_obs - 1)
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
    """Convenience wrapper: DSR computed from a daily-returns series."""
    r = returns.dropna().values
    if len(r) < 10 or r.std() == 0:
        return float("nan")
    pp_sharpe = r.mean() / r.std()
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurtosis() + 3.0)  # scipy/pandas kurtosis is excess
    return deflated_sharpe_ratio(pp_sharpe, n_trials, len(r), skew, kurt)


def compute_pbo(returns_by_strategy: dict[str, pd.Series], n_folds: int = 6,
                periods_per_year: int = TRADING_DAYS) -> float:
    """Probability of Backtest Overfitting across a set of candidate strategies.

    ``returns_by_strategy`` maps strategy name -> daily-returns series. Splits the common
    date range into ``n_folds`` blocks, evaluates every C(n_folds, n_folds/2) in-sample /
    out-of-sample partition, and returns the fraction of partitions where the IS-best
    strategy ranks below the OOS median. NaN if fewer than two strategies / too little data.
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


def sharpe_distribution(path_returns: pd.DataFrame,
                        periods_per_year: int = TRADING_DAYS) -> dict:
    """Annualised Sharpe of each column (e.g. each CPCV backtest path) and its summary.

    Returns ``values`` (list, column order) plus ``mean``, ``std`` (ddof=1), ``min`` and the
    5th percentile ``p5`` over the finite values; NaN when there are none.
    """
    values = [sharpe(path_returns[c], periods_per_year=periods_per_year)
              for c in path_returns.columns]
    finite = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if finite.size == 0:
        nan = float("nan")
        return {"values": values, "mean": nan, "std": nan, "min": nan, "p5": nan}
    return {
        "values": values,
        "mean": float(finite.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
        "min": float(finite.min()),
        "p5": float(np.percentile(finite, 5)),
    }


# --------------------------------------------------------------------------- #
# Aggregate summary
# --------------------------------------------------------------------------- #
def summary_metrics(equity: pd.Series, returns: pd.Series | None = None,
                    weights: pd.DataFrame | None = None, n_trials: int = 1,
                    periods_per_year: int = TRADING_DAYS) -> dict:
    """Full metric dict for one strategy — the canonical schema used everywhere."""
    equity = equity.dropna()
    if returns is None:
        returns = to_returns(equity)
    returns = returns.dropna()

    return {
        "total_return": total_return(equity),
        "cagr": cagr(equity, periods_per_year),
        "volatility": annual_volatility(returns, periods_per_year),
        "sharpe": sharpe(returns, periods_per_year=periods_per_year),
        "sortino": sortino(returns, periods_per_year=periods_per_year),
        "calmar": calmar(equity, periods_per_year),
        "max_drawdown": max_drawdown(equity),
        "turnover": average_turnover(weights) if weights is not None else float("nan"),
        "dsr": deflated_sharpe_from_returns(returns, max(n_trials, 1)),
        "n_periods": len(returns),
    }


METRIC_LABELS = {
    "total_return": "Total Return",
    "cagr": "CAGR",
    "volatility": "Volatility",
    "sharpe": "Sharpe",
    "sortino": "Sortino",
    "calmar": "Calmar",
    "max_drawdown": "Max Drawdown",
    "turnover": "Avg Turnover",
    "dsr": "Deflated Sharpe",
    "n_periods": "N Periods",
}

# Metrics expressed as percentages when formatted for display.
PERCENT_METRICS = {"total_return", "cagr", "volatility", "max_drawdown", "turnover"}
