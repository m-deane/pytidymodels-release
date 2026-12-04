"""Structural-break tests that need no ``ruptures``: Chow, CUSUM and sup-F.

All three regress ``y`` on ``X`` (a constant only when ``X`` is omitted) and ask
whether the coefficients are stable. Only numpy, scipy and statsmodels are used.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import stats


def _design(y, X) -> tuple:
    y = np.asarray(y, dtype=float).ravel()
    if X is None:
        D = np.ones((len(y), 1))
    else:
        D = np.asarray(X, dtype=float)
        if D.ndim == 1:
            D = D[:, None]
        D = np.column_stack([np.ones(len(y)), D])
    if len(D) != len(y):
        raise ValueError("y and X must have the same number of rows")
    return y, D


def _ssr(y: np.ndarray, D: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ beta
    return float(r @ r)


def _chow_f(y: np.ndarray, D: np.ndarray, k: int) -> float:
    n, p = D.shape
    ssr_full = _ssr(y, D)
    ssr_split = _ssr(y[:k], D[:k]) + _ssr(y[k:], D[k:])
    return ((ssr_full - ssr_split) / p) / (ssr_split / (n - 2 * p))


def chow_test(y, X=None, break_index: int = 0) -> Dict[str, float]:
    """Chow test for a coefficient break at a KNOWN position.

    ``break_index`` is the first row of the second regime.
    """
    y, D = _design(y, X)
    n, p = D.shape
    if not (p < break_index <= n - p):
        raise ValueError("break_index leaves too few rows in one regime")
    f = _chow_f(y, D, int(break_index))
    return {
        "statistic": float(f),
        "p_value": float(stats.f.sf(f, p, n - 2 * p)),
        "df1": p,
        "df2": n - 2 * p,
        "break_index": int(break_index),
    }


def cusum_test(y, X=None) -> Dict[str, float]:
    """OLS-residual CUSUM test of parameter stability (Ploberger-Kramer)."""
    from statsmodels.stats.diagnostic import breaks_cusumolsresid

    y, D = _design(y, X)
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    stat, pval, _crit = breaks_cusumolsresid(y - D @ beta, ddof=D.shape[1])
    return {"statistic": float(stat), "p_value": float(pval)}


def sup_f_test(y, X=None, trim: float = 0.15, n_boot: int = 199, seed: int = 0) -> Dict[str, float]:
    """Quandt-Andrews sup-F test for ONE break at an UNKNOWN date.

    The statistic is the largest Chow F over candidate dates in the central
    ``1 - 2*trim`` of the sample. Its null distribution is non-standard, so the
    p-value comes from a seeded fixed-regressor residual bootstrap.
    """
    y, D = _design(y, X)
    n, p = D.shape
    lo = max(int(np.ceil(trim * n)), p + 1)
    hi = min(int(np.floor((1 - trim) * n)), n - p - 1)
    if hi < lo:
        raise ValueError("series too short for this trim")
    cands = np.arange(lo, hi + 1)

    def _sup(yy: np.ndarray):
        fs = np.array([_chow_f(yy, D, int(k)) for k in cands])
        j = int(np.argmax(fs))
        return float(fs[j]), int(cands[j])

    stat, k_hat = _sup(y)
    out = {"statistic": stat, "break_index": k_hat, "trim": trim}
    if n_boot > 0:
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        fitted, resid = D @ beta, y - D @ beta
        rng = np.random.default_rng(seed)
        exceed = 0
        for _ in range(n_boot):
            yb = fitted + rng.choice(resid, size=n, replace=True)
            exceed += _sup(yb)[0] >= stat
        out["p_value"] = float((exceed + 1) / (n_boot + 1))
    else:
        out["p_value"] = float("nan")
    return out
