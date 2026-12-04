"""Heteroscedasticity test battery: Breusch-Pagan, White, Goldfeld-Quandt.

Extends the Breusch-Pagan statistic that the OLS engines already report to the
other two classical tests from R (``lmtest::bptest`` / ``lmtest::gqtest`` and
White's test via ``skedastic::white`` / ``car::ncvTest``-style workflows). The
results use the same shape as the existing Breusch-Pagan entries in the
``stats`` frame: a ``<name>_stat`` / ``<name>_p`` metric pair per test.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd

HETEROSCEDASTICITY_TESTS = ("breusch_pagan", "white", "goldfeld_quandt")

# White's auxiliary regression has k(k+1)/2 columns for k design columns, so its
# design grows with the square of the predictor count. Above this many cells
# (rows x auxiliary columns, about 160 MB of float64) the test is skipped.
WHITE_MAX_CELLS = 20_000_000


class _OverBudget(Exception):
    def __init__(self, cells: int):
        super().__init__(cells)
        self.cells = cells


def _has_constant(X: np.ndarray) -> bool:
    return bool(np.any(np.all(np.isclose(X, X[0]), axis=0)))


def heteroscedasticity_tests(
    residuals: Any,
    exog: Any,
    endog: Optional[Any] = None,
    tests: Optional[Iterable[str]] = None,
    alternative: str = "increasing",
    drop: Optional[float] = None,
    white_max_cells: Optional[int] = WHITE_MAX_CELLS,
    _warn_skip: bool = True,
) -> pd.DataFrame:
    """Run Breusch-Pagan, White and Goldfeld-Quandt tests on a regression fit.

    Null hypothesis for every test is homoscedastic errors, so a small
    ``p_value`` indicates heteroscedasticity. A test that cannot be computed
    (too few rows for the White auxiliary regression, missing ``endog`` for
    Goldfeld-Quandt, singular design) yields NaN rather than raising.

    Parameters
    ----------
    residuals : array-like
        Residuals of the fitted model, length n.
    exog : array-like or DataFrame
        Design matrix of the fit (n, k), exactly as fitted. A constant column
        is added for the Breusch-Pagan and White auxiliary regressions when none
        is present; Goldfeld-Quandt refits the regression on ``exog`` unchanged,
        so pass a no-intercept design for a no-intercept fit.
    endog : array-like, optional
        Response of the fit. Needed only for Goldfeld-Quandt, which refits the
        regression on the two ends of the sample.
    tests : iterable of str, optional
        Subset of ``("breusch_pagan", "white", "goldfeld_quandt")``. Defaults
        to all three, in that order.
    alternative : {"increasing", "decreasing", "two-sided"}
        Goldfeld-Quandt alternative. Observations are taken in their given
        order (like R ``gqtest`` with ``order.by=NULL``); sort the data by the
        suspect regressor first to test against that variable.
    drop : float, optional
        Fraction of central observations dropped by Goldfeld-Quandt
        (R ``fraction``). Default 0 (none), matching R.
    white_max_cells : int or None, default 20_000_000
        Size budget for White's auxiliary design (rows x k(k+1)/2 columns).
        Over the budget the White result is NaN and a ``UserWarning`` names the
        size; ``None`` removes the budget.

    Returns
    -------
    pandas.DataFrame
        Columns ``test``, ``statistic``, ``p_value`` (BP: LM statistic;
        White: LM statistic; Goldfeld-Quandt: F statistic).

    Raises
    ------
    ValueError
        If an unknown test name is requested or the inputs disagree in length.

    Examples
    --------
    >>> import numpy as np, statsmodels.api as sm
    >>> x = np.linspace(1, 10, 100); X = sm.add_constant(x)
    >>> y = 1 + 2 * x + np.random.default_rng(0).normal(size=100) * x
    >>> res = sm.OLS(y, X).fit()
    >>> heteroscedasticity_tests(res.resid, X, endog=y)  # doctest: +SKIP
    """
    import statsmodels.stats.diagnostic as smd

    names = list(HETEROSCEDASTICITY_TESTS) if tests is None else list(tests)
    unknown = [t for t in names if t not in HETEROSCEDASTICITY_TESTS]
    if unknown:
        raise ValueError(
            f"Unknown heteroscedasticity test(s) {unknown}; choose from "
            f"{list(HETEROSCEDASTICITY_TESTS)}"
        )

    resid = np.asarray(residuals, dtype=float).ravel()
    X = np.asarray(exog, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[0] != resid.shape[0]:
        raise ValueError(
            f"residuals ({resid.shape[0]}) and exog ({X.shape[0]}) must have the same length"
        )
    y = None if endog is None else np.asarray(endog, dtype=float).ravel()
    if y is not None and y.shape[0] != resid.shape[0]:
        raise ValueError(f"endog ({y.shape[0]}) and residuals ({resid.shape[0]}) differ in length")
    # Breusch-Pagan and White regress squared residuals on the design and need a
    # constant; Goldfeld-Quandt refits the original regression, so it uses the
    # design exactly as fitted (a no-intercept fit stays without one).
    X_fit = X
    if X.shape[0] > 0 and not _has_constant(X):
        X = np.column_stack([np.ones(X.shape[0]), X])

    if drop is not None and drop == 0:
        drop = None  # statsmodels cannot slice with a float 0.0
    rows = []
    for name in names:
        stat = p = np.nan
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if name == "breusch_pagan":
                    stat, p = smd.het_breuschpagan(resid, X)[:2]
                elif name == "white":
                    k = X.shape[1]
                    cells = X.shape[0] * (k * (k + 1) // 2)
                    if white_max_cells is not None and cells > white_max_cells:
                        raise _OverBudget(cells)
                    stat, p = smd.het_white(resid, X)[:2]
                elif y is not None:
                    stat, p = smd.het_goldfeldquandt(y, X_fit, drop=drop, alternative=alternative)[
                        :2
                    ]
        except _OverBudget as over:
            if _warn_skip:
                warnings.warn(
                    f"White test skipped: its auxiliary design would hold {over.cells:,} "
                    f"cells (budget {white_max_cells:,}). Pass white_max_cells=None to run it.",
                    UserWarning,
                    stacklevel=2,
                )
            stat = p = np.nan
        except (ValueError, IndexError, np.linalg.LinAlgError, ZeroDivisionError):
            stat = p = np.nan
        rows.append({"test": name, "statistic": float(stat), "p_value": float(p)})
    return pd.DataFrame(rows, columns=["test", "statistic", "p_value"])


_STAT_KEYS = {
    "white": ("white_stat", "white_p"),
    "goldfeld_quandt": ("goldfeld_quandt_stat", "goldfeld_quandt_p"),
}


def heteroscedasticity_stats(
    residuals: Any,
    exog: Any,
    endog: Optional[Any] = None,
    white_max_cells: Optional[int] = WHITE_MAX_CELLS,
) -> Dict[str, float]:
    """White and Goldfeld-Quandt as ``stats``-frame metric pairs.

    Returns ``white_stat``, ``white_p``, ``goldfeld_quandt_stat`` and
    ``goldfeld_quandt_p`` (the Breusch-Pagan pair is reported by the engines
    themselves). Values are NaN when a test cannot be computed or White's
    auxiliary design is over ``white_max_cells`` (skipped silently here, since
    the engines call this on every ``extract_outputs``).
    """
    out: Dict[str, float] = {}
    frame = heteroscedasticity_tests(
        residuals,
        exog,
        endog,
        tests=list(_STAT_KEYS),
        white_max_cells=white_max_cells,
        _warn_skip=False,
    )
    for _, r in frame.iterrows():
        k_stat, k_p = _STAT_KEYS[r["test"]]
        out[k_stat] = r["statistic"]
        out[k_p] = r["p_value"]
    return out


__all__ = [
    "heteroscedasticity_tests",
    "heteroscedasticity_stats",
    "HETEROSCEDASTICITY_TESTS",
    "WHITE_MAX_CELLS",
]
