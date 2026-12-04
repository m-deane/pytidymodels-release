"""
Overlapping-aware inference toolkit for statistics computed over overlapping
cohort/horizon windows.

Problem context
---------------
Signal-assessment statistics (rolling ICs, walk-forward slopes, autocorrelations)
are almost always computed over *overlapping* windows — e.g. a 12-month rolling
IC window slides one month at a time, so consecutive IC estimates share 11/12
of their data.  Classical OLS and Pearson p-values assume i.i.d. residuals.
When residuals are positively autocorrelated (as they inevitably are when windows
overlap), standard errors are **understated** and p-values are **anti-conservative**
(they reject H0 too often).

This module provides two complementary remedies:

1. **HAC (Heteroscedasticity- and Autocorrelation-Consistent) standard errors**
   via Newey-West.  Correct OLS SEs analytically without resampling; fast but
   parametric (assumes correct model specification).

2. **Stationary block bootstrap** (Politis & Romano 1994).  Resample the
   *observed* series in blocks, preserving within-block autocorrelation, to
   build an empirical null or CI.  Non-parametric and robust to unknown
   autocorrelation structure; slower but assumption-light.

Limitations
-----------
- HAC is consistent only as n → ∞; finite-sample coverage can be off for small n.
- The block bootstrap is only valid for *strictly stationary* series; non-stationary
  series (trending divergence, for example) should be differenced first.
- Block length selection is a bias-variance trade-off: too short → residual
  autocorrelation leaks through; too long → variance blows up.  The n^(1/3)
  default is a standard rule-of-thumb (Hall et al. 1995).
- ``effective_sample_size`` is a rough guide, not a formal degrees-of-freedom
  calculation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal

import numpy as np
import statsmodels.api as sm

from py_signals.exceptions import ConfigurationError, InsufficientDataError

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_finite(arr: np.ndarray, name: str) -> np.ndarray:
    """Return *arr* unchanged if all entries are finite, else raise.

    Rejecting non-finite inputs up-front prevents NaN/Inf from silently
    propagating through OLS or the bootstrap (which would yield NaN
    statistics that masquerade as real results).
    """
    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ConfigurationError(
            f"{name} contains {n_bad} non-finite value(s) (NaN or inf); "
            "drop or impute them before calling this function.",
            parameter=name,
        )
    return arr


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def auto_maxlags(n: int) -> int:
    """
    Newey-West rule-of-thumb lag truncation parameter.

    Uses the formula ``floor(4 * (n / 100) ** (2 / 9))``, clamped to a
    minimum of 1.  This is the standard recommendation in Newey & West (1994)
    for automatic bandwidth selection.

    Parameters
    ----------
    n : int
        Number of observations.

    Returns
    -------
    int
        Suggested maximum lag for Newey-West HAC covariance estimation.

    Examples
    --------
    >>> auto_maxlags(100)
    4
    >>> auto_maxlags(500)
    6
    >>> auto_maxlags(10)
    1
    """
    return max(1, math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def hac_slope_test(
    x: np.ndarray,
    y: np.ndarray,
    *,
    maxlags: int | None = None,
) -> dict:
    """
    OLS regression of *y* on *x* with Newey-West HAC standard errors.

    Why HAC?  Overlapping windows produce residuals whose autocorrelation
    structure violates the OLS i.i.d. assumption.  Newey-West (1987) provides
    a heteroscedasticity- and autocorrelation-consistent covariance estimator
    that inflates standard errors appropriately, giving honest t-statistics
    and p-values even when residuals are serially correlated.

    Assumptions / limits
    --------------------
    - Both series must be covariance-stationary (or at least asymptotically so).
    - HAC is a large-sample correction; for n < 30 the coverage is unreliable.
    - The correction parameter ``maxlags`` should be at most n // 4 in practice;
      use :func:`auto_maxlags` if unsure.

    Parameters
    ----------
    x : np.ndarray
        1-D regressor array.
    y : np.ndarray
        1-D dependent variable, same length as *x*.
    maxlags : int, optional
        Newey-West lag truncation.  If ``None``, :func:`auto_maxlags` is used.

    Returns
    -------
    dict
        Keys:

        - ``slope`` : float — OLS slope coefficient.
        - ``intercept`` : float — OLS intercept.
        - ``hac_se`` : float — HAC standard error of the slope.
        - ``t_stat`` : float — HAC t-statistic for H0: slope = 0.
        - ``p_value`` : float — two-sided p-value from the HAC t-test.
        - ``maxlags`` : int — lag parameter used.
        - ``n`` : int — number of observations.

    Raises
    ------
    InsufficientDataError
        If fewer than 3 observations are supplied.
    ConfigurationError
        If *x* and *y* differ in length, if either contains non-finite values
        (NaN/inf), if *x* has zero variance (constant regressor — the slope is
        unidentified), or if ``maxlags`` is negative.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> x = rng.standard_normal(120)
    >>> y = 0.5 * x + rng.standard_normal(120)
    >>> result = hac_slope_test(x, y)
    >>> result['slope']  # near 0.5
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = len(x)

    if len(y) != n:
        raise ConfigurationError(
            f"x and y must have the same length (got {n} and {len(y)}).",
            parameter="y",
        )

    if n < 3:
        raise InsufficientDataError(
            "hac_slope_test requires at least 3 observations.",
            required=3,
            actual=n,
        )

    _require_finite(x, "x")
    _require_finite(y, "y")

    # A constant regressor makes the slope unidentified.  statsmodels' pinv
    # would silently distribute the fit across the constant and the collinear
    # regressor column, fabricating a meaningless slope and p-value, so we
    # reject this case explicitly instead.
    if np.ptp(x) == 0.0:
        raise ConfigurationError(
            "x has zero variance (constant regressor); the slope is unidentified.",
            parameter="x",
        )

    if maxlags is not None and maxlags < 0:
        raise ConfigurationError(
            f"maxlags must be a non-negative integer, got {maxlags}.",
            parameter="maxlags",
        )

    L = maxlags if maxlags is not None else auto_maxlags(n)

    X = sm.add_constant(x, has_constant="add")
    if L == 0:
        # No lags: the plain (non-robust) OLS standard error, for comparison
        # against the HAC one. Normal reference, as in the HAC branch.
        fit = sm.OLS(y, X).fit(use_t=False)
    else:
        fit = sm.OLS(y, X).fit(
            cov_type="HAC",
            cov_kwds={"maxlags": L, "use_correction": True},
        )

    intercept = float(fit.params[0])
    slope = float(fit.params[1])
    hac_se = float(fit.bse[1])
    t_stat = float(fit.tvalues[1])
    p_value = float(fit.pvalues[1])

    return {
        "slope": slope,
        "intercept": intercept,
        "hac_se": hac_se,
        "t_stat": t_stat,
        "p_value": p_value,
        "maxlags": L,
        "n": n,
    }


def stationary_block_bootstrap(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 2000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """
    Politis-Romano stationary block bootstrap for a 1-D or 2-D array.

    The stationary block bootstrap (Politis & Romano 1994) samples *geometric*
    block lengths (mean = ``block_length``) and wraps the series circularly,
    preserving the within-block autocorrelation structure.  Geometric block
    lengths (rather than fixed-length blocks) ensure the resampled series is
    stationary.

    Why not i.i.d. bootstrap?  Standard i.i.d. bootstrap destroys the
    autocorrelation in the data.  When statistics are computed over overlapping
    windows the autocorrelation is the *signal of interest* (it determines how
    much information is really independent), so it must be preserved during
    resampling.

    Assumptions / limits
    --------------------
    - The series must be strictly stationary.  Strongly trending or
      non-stationary series should be differenced first.
    - Block length selection is ad-hoc; the default n^(1/3) rule-of-thumb
      works well when autocorrelation decays geometrically.
    - Circular wrapping makes the marginal distribution of each element
      correct but introduces a small bias at the wrap point; negligible for
      large n.

    Parameters
    ----------
    data : np.ndarray
        1-D array of observations, or a 2-D array whose rows are observations
        (columns stay together within a resampled row).
    statistic : callable
        Function ``ndarray -> float`` applied to each bootstrap resample, which
        has the same shape as ``data``.
    n_resamples : int, default 2000
        Number of bootstrap resamples.
    block_length : int, optional
        Mean block length for the geometric distribution.  Defaults to
        ``max(1, round(n ** (1/3)))``.
    rng : np.random.Generator or int or None, optional
        Random number generator or seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape ``(n_resamples,)`` — the bootstrap distribution of *statistic*.

    Raises
    ------
    InsufficientDataError
        If ``len(data) < 2``.
    ConfigurationError
        If *data* has more than 2 dimensions, contains non-finite values, if
        ``n_resamples < 1``, or if an
        explicit ``block_length`` is non-positive.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> data = rng.standard_normal(200)
    >>> boot = stationary_block_bootstrap(data, np.mean, n_resamples=500, rng=42)
    >>> boot.shape
    (500,)
    """
    data = np.asarray(data, dtype=float)
    if data.ndim == 0 or data.ndim > 2:
        raise ConfigurationError(
            f"data must be 1-D or 2-D (rows are observations), got {data.ndim}-D.",
            parameter="data",
        )
    n = data.shape[0]

    if n < 2:
        raise InsufficientDataError(
            "stationary_block_bootstrap requires at least 2 observations.",
            required=2,
            actual=n,
        )

    _require_finite(data, "data")

    if n_resamples < 1:
        raise ConfigurationError(
            f"n_resamples must be a positive integer, got {n_resamples}.",
            parameter="n_resamples",
        )

    if block_length is not None and block_length < 1:
        raise ConfigurationError(
            f"block_length must be a positive integer, got {block_length}.",
            parameter="block_length",
        )

    rng_obj = np.random.default_rng(rng)
    L = block_length if block_length is not None else max(1, round(n ** (1.0 / 3.0)))

    # Probability of ending a block (geometric distribution parameter)
    # P(block_length = k) = (1-p)^(k-1) * p  =>  E[block_length] = 1/p  =>  p = 1/L
    p_end = 1.0 / L

    boot_stats = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        resample = np.empty(data.shape, dtype=float)
        pos = 0  # position in the output buffer

        while pos < n:
            # Draw a random starting index (uniform over the circular series)
            start = int(rng_obj.integers(0, n))

            # Draw block length from geometric distribution (at least 1)
            # Geometric(p) via inverse CDF: k = ceil(log(U) / log(1-p))
            # Use numpy's geometric which gives values >= 1
            block_len = int(rng_obj.geometric(p_end))
            block_len = min(block_len, n - pos)  # don't overshoot buffer

            # Circular slice
            indices = np.arange(start, start + block_len) % n
            resample[pos : pos + block_len] = data[indices]
            pos += block_len

        boot_stats[i] = statistic(resample)

    return boot_stats


def block_bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> tuple[float, float]:
    """
    Percentile confidence interval via the stationary block bootstrap.

    Uses the percentile method: the CI is the (alpha/2, 1 - alpha/2) quantiles
    of the bootstrap distribution.  This is consistent but may under-cover for
    skewed statistics; use a bias-corrected-accelerated (BCa) approach if
    higher accuracy is needed.

    Parameters
    ----------
    data : np.ndarray
        1-D array of observations, or a 2-D array whose rows are observations.
    statistic : callable
        Function ``ndarray -> float`` applied to each bootstrap resample.
    alpha : float, default 0.05
        Significance level; the function returns a ``1 - alpha`` CI.
    n_resamples : int, default 2000
        Number of bootstrap resamples.
    block_length : int, optional
        Mean block length (see :func:`stationary_block_bootstrap`).
    rng : np.random.Generator or int or None, optional
        Random number generator or seed for reproducibility.

    Returns
    -------
    tuple[float, float]
        Lower and upper bound of the ``1 - alpha`` percentile CI.

    Raises
    ------
    InsufficientDataError
        Propagated from :func:`stationary_block_bootstrap`.
    ConfigurationError
        If ``alpha`` is not strictly inside ``(0, 1)``, or propagated from
        :func:`stationary_block_bootstrap` for bad inputs.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> data = rng.standard_normal(300) + 1.0  # true mean = 1.0
    >>> lo, hi = block_bootstrap_ci(data, np.mean, alpha=0.05, rng=0)
    >>> lo < 1.0 < hi
    True
    """
    if not 0.0 < alpha < 1.0:
        raise ConfigurationError(
            f"alpha must be strictly between 0 and 1, got {alpha}.",
            parameter="alpha",
        )

    boot = stationary_block_bootstrap(
        data,
        statistic,
        n_resamples=n_resamples,
        block_length=block_length,
        rng=rng,
    )
    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def block_bootstrap_pvalue(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    *,
    null_value: float = 0.0,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    n_resamples: int = 2000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> float:
    """
    Bootstrap p-value for H0: ``statistic(data) == null_value``.

    The bootstrap distribution is *recentred* on ``null_value`` before
    computing the tail probability.  Recentring (subtracting the observed
    statistic and adding ``null_value``) creates a distribution consistent
    with H0 while preserving the autocorrelation structure, following the
    recommendation in Davison & Hinkley (1997, §4.4).

    Monte-Carlo p-values use the ``(count + 1) / (n_resamples + 1)`` plus-one
    correction (Davison & Hinkley 1997, §4.2; Phipson & Smyth 2010): because
    the observed statistic is itself a valid realisation of the resampling
    process, an exact-zero p-value is never appropriate.  The smallest p-value
    this function can return is therefore ``1 / (n_resamples + 1)``.

    Parameters
    ----------
    data : np.ndarray
        1-D array of observations, or a 2-D array whose rows are observations.
    statistic : callable
        Function ``ndarray -> float``.
    null_value : float, default 0.0
        Hypothesised value of the statistic under H0.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
        Direction of the alternative hypothesis.
    n_resamples : int, default 2000
        Number of bootstrap resamples.
    block_length : int, optional
        Mean block length (see :func:`stationary_block_bootstrap`).
    rng : np.random.Generator or int or None, optional
        Random number generator or seed for reproducibility.

    Returns
    -------
    float
        Bootstrap p-value in [0, 1].

    Raises
    ------
    InsufficientDataError
        Propagated from :func:`stationary_block_bootstrap`.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> data = rng.standard_normal(200) + 2.0   # clearly != 0
    >>> p = block_bootstrap_pvalue(data, np.mean, null_value=0.0, rng=0)
    >>> p < 0.05
    True
    >>> p_null = block_bootstrap_pvalue(data, np.mean,
    ...     null_value=float(np.mean(data)), rng=0)
    >>> p_null > 0.05   # should be large — null equals the sample estimate
    True
    """
    valid_alternatives = ("two-sided", "greater", "less")
    if alternative not in valid_alternatives:
        raise ValueError(
            f"alternative must be one of {valid_alternatives!r}, got {alternative!r}."
        )

    boot = stationary_block_bootstrap(
        data,
        statistic,
        n_resamples=n_resamples,
        block_length=block_length,
        rng=rng,
    )

    observed = float(statistic(np.asarray(data, dtype=float)))

    # Recentre the bootstrap distribution on null_value
    recentred = boot - observed + null_value

    # Count how many resamples are at least as extreme as the observed
    # statistic, then apply the (count + 1) / (B + 1) plus-one correction so
    # the p-value is never exactly zero (the observed statistic is itself a
    # valid resampling outcome).
    n_boot = len(boot)
    if alternative == "two-sided":
        count = int(
            np.sum(np.abs(recentred - null_value) >= abs(observed - null_value))
        )
    elif alternative == "greater":
        count = int(np.sum(recentred >= observed))
    else:  # less
        count = int(np.sum(recentred <= observed))

    p_value = (count + 1) / (n_boot + 1)

    # Clip for floating-point rounding safety (p is already in (0, 1]).
    return float(np.clip(p_value, 0.0, 1.0))


def effective_sample_size(n: int, block_length: int) -> float:
    """
    Rough overlap-adjusted effective sample size.

    When observations are drawn from overlapping windows each of length
    ``block_length``, only approximately ``n / block_length`` blocks are
    independent.  This quantity is therefore a rough upper bound on the
    effective degrees of freedom.

    This is deliberately a heuristic — the true effective sample size
    depends on the autocorrelation structure of the series, which is data-
    dependent.  Use this as a quick sanity check, not as an input to formal
    inference (for that, use HAC or the block bootstrap directly).

    Parameters
    ----------
    n : int
        Total number of observations.
    block_length : int
        Block length (e.g. the overlap window size or the mean block length
        used in the block bootstrap).

    Returns
    -------
    float
        Approximate effective sample size ``n / block_length``.

    Raises
    ------
    ConfigurationError
        If ``block_length`` is not a positive integer, or if ``n`` is negative.

    Examples
    --------
    >>> effective_sample_size(120, 12)
    10.0
    >>> effective_sample_size(500, 5)
    100.0
    """
    if block_length < 1:
        raise ConfigurationError(
            f"block_length must be a positive integer, got {block_length}.",
            parameter="block_length",
        )
    if n < 0:
        raise ConfigurationError(
            f"n must be non-negative, got {n}.",
            parameter="n",
        )
    return n / block_length
