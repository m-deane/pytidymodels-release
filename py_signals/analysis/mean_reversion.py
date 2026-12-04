"""
Half-life of mean reversion for a divergence series (diagnostic).

Question answered
-----------------
"How fast does a divergence decay back toward its long-run mean?"  This is a
*diagnostic*, not a trade signal: it characterises the speed of mean reversion
of the fundamental-vs-forward divergence, which informs *how long* a convergence
view might need to play out — but it never recommends a position.

Two equivalent parameterisations
--------------------------------
The discrete AR(1) model and the continuous-time Ornstein-Uhlenbeck (OU) process
describe the same mean-reverting dynamics.

AR(1) (discrete):

    x_t = c + phi * x_{t-1} + eps_t,   eps_t ~ N(0, sigma_eps^2)

with long-run mean ``mu = c / (1 - phi)``.  For ``0 < phi < 1`` the process is
stationary and reverts to ``mu``; the number of steps for a deviation to halve is

    half_life = -ln(2) / ln(phi).

OU (continuous):

    dX_t = theta * (mu - X_t) dt + sigma dW_t

with mean-reversion speed ``theta > 0``.  Sampling the OU process at interval
``dt`` produces an exact AR(1) with ``phi = exp(-theta * dt)``, hence the mapping

    theta = -ln(phi) / dt,
    half_life = ln(2) / theta = -ln(2) / ln(phi) * dt.

When ``dt = 1`` the AR(1) and OU half-lives coincide (in units of one step).

Edge cases
----------
- ``phi >= 1`` (unit root / explosive): the series is non-stationary, there is no
  finite half-life.  ``half_life=None``, ``is_mean_reverting=False`` — *no*
  exception is raised (non-stationarity is a legitimate, informative finding).
- ``phi <= 0`` (oscillatory): ``ln(phi)`` is undefined for ``phi < 0`` and
  ``-inf`` at ``phi == 0``.  Such a process still reverts in *magnitude* but
  alternates sign each step, so a "half-life" in the smooth-decay sense is not
  meaningful.  We report ``half_life=None`` and ``is_mean_reverting=False`` (the
  strict ``0 < phi < 1`` definition), again without raising.

Assumptions / limits
--------------------
- A single, stationary regime is assumed.  A series that switches between a
  mean-reverting and a trending regime will yield a blended, hard-to-interpret
  half-life; segment by regime first (see ``detect_regime_breaks``).
- The AR(1) form assumes the *level* of the divergence is mean-reverting.  A
  trending (non-stationary) divergence should be differenced or detrended first.
- Confidence intervals use the stationary block bootstrap (Politis & Romano
  1994) reused from :mod:`py_signals.analysis.inference`, which is
  serial-dependence aware — appropriate here because the series is, by
  construction, autocorrelated.  An i.i.d. bootstrap would understate the CI.

Scope note
----------
Diagnostic only.  This module characterises decay speed; it does not size
positions, generate entry/exit signals, or backtest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from py_signals.analysis.inference import stationary_block_bootstrap
from py_signals.exceptions import ConfigurationError, InsufficientDataError
from py_signals.utils.validation import _apply_as_of, _has_multiple_groups

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel

_MIN_OBS = 5


@dataclass(frozen=True)
class HalfLifeEstimate:
    """
    Result of a half-life-of-mean-reversion estimate.

    Attributes
    ----------
    half_life : float | None
        Estimated half-life in units of ``dt`` (steps when ``dt=1``).  ``None``
        when the series is non-stationary (``phi >= 1``) or oscillatory
        (``phi <= 0``), where no smooth-decay half-life exists.
    phi : float
        Fitted AR(1) autoregressive coefficient (the lag-1 slope).
    theta : float | None
        OU mean-reversion speed ``-ln(phi) / dt``.  ``None`` when ``phi`` is
        outside ``(0, 1)`` (``ln(phi)`` undefined or non-positive speed).
    long_run_mean : float
        Estimated long-run mean ``mu = c / (1 - phi)`` when ``phi != 1``; falls
        back to the sample mean when ``phi`` is at/above the unit root.
    sigma : float
        Standard deviation of the AR(1) residuals (innovation scale).
    is_mean_reverting : bool
        ``True`` iff ``0 < phi < 1`` (strictly stationary, smooth decay).
    n : int
        Number of observations in the series.
    ci : tuple[float, float] | None
        ``(low, high)`` confidence interval for ``half_life`` from the block
        bootstrap, or ``None`` when ``ci=False``, the point estimate is ``None``,
        or the bootstrap produced no finite mean-reverting resamples.
    method : str
        ``'ar1'`` or ``'ou'`` — the parameterisation requested.
    dt : float
        Sampling interval used in the OU mapping.
    ci_method : str
        ``'basic'`` (bias-corrected) or ``'percentile'`` — the bootstrap CI rule
        used.  Both bootstrap ``phi`` and map endpoints through the half-life
        transform; ``'basic'`` additionally recentres on the point estimate to
        correct the block-bootstrap downward bias in ``phi``.
    """

    half_life: float | None
    phi: float
    theta: float | None
    long_run_mean: float
    sigma: float
    is_mean_reverting: bool
    n: int
    ci: tuple[float, float] | None
    method: str
    dt: float
    ci_method: str


def _fit_ar1(x: np.ndarray) -> tuple[float, float, float, float]:
    """
    Fit ``x_t = c + phi * x_{t-1} + eps_t`` by OLS.

    Returns ``(phi, intercept_c, long_run_mean, sigma)`` where ``sigma`` is the
    residual standard deviation.  Uses a closed-form OLS on the lagged pair to
    avoid a statsmodels dependency in the hot bootstrap loop.
    """
    x = np.asarray(x, dtype=float).ravel()
    x_lag = x[:-1]
    x_cur = x[1:]
    n_pairs = x_lag.size

    # Closed-form simple linear regression of x_cur on x_lag.
    mean_lag = x_lag.mean()
    mean_cur = x_cur.mean()
    centred_lag = x_lag - mean_lag
    denom = float(np.dot(centred_lag, centred_lag))

    if denom == 0.0:
        # Constant series: no information about phi; treat as a degenerate
        # (perfectly persistent) fit so callers see a non-mean-reverting result.
        return 1.0, 0.0, mean_cur, 0.0

    phi = float(np.dot(centred_lag, x_cur - mean_cur) / denom)
    intercept = float(mean_cur - phi * mean_lag)

    residuals = x_cur - (intercept + phi * x_lag)
    # Population-style residual scale; n_pairs - 2 dof when estimable.
    dof = max(1, n_pairs - 2)
    sigma = float(math.sqrt(float(np.dot(residuals, residuals)) / dof))

    if phi != 1.0:
        long_run_mean = intercept / (1.0 - phi)
    else:
        long_run_mean = float(x.mean())

    return phi, intercept, long_run_mean, sigma


def _half_life_from_phi(phi: float, dt: float) -> float | None:
    """Map an AR(1) ``phi`` to a half-life, or ``None`` when undefined."""
    if not (0.0 < phi < 1.0):
        # phi >= 1: non-stationary (no finite half-life).
        # phi <= 0: oscillatory / undefined ln — no smooth-decay half-life.
        return None
    # half_life = -ln(2) / ln(phi) * dt = ln(2) / theta, with theta = -ln(phi)/dt.
    return float(-math.log(2.0) / math.log(phi) * dt)


def estimate_half_life(
    series: np.ndarray | pd.Series | list[float],
    *,
    method: Literal["ar1", "ou"] = "ar1",
    dt: float = 1.0,
    ci: bool = True,
    ci_method: Literal["basic", "percentile"] = "basic",
    alpha: float = 0.05,
    n_resamples: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
) -> HalfLifeEstimate:
    """
    Estimate the half-life of mean reversion of a divergence series.

    Fits an AR(1) model ``x_t = c + phi * x_{t-1} + eps_t`` and converts the
    autoregressive coefficient ``phi`` into a half-life.  The AR(1) and
    Ornstein-Uhlenbeck (OU) descriptions are equivalent: ``phi = exp(-theta*dt)``,
    so ``theta = -ln(phi)/dt`` and ``half_life = ln(2)/theta = -ln(2)/ln(phi)*dt``.

    This is a **diagnostic** of decay speed, not a trade signal.

    Parameters
    ----------
    series : array-like
        1-D divergence series ordered in time (e.g. one horizon of a single
        cohort, or a target period's divergence through time).  Must contain
        only finite values.
    method : {'ar1', 'ou'}, default 'ar1'
        Parameterisation reported.  Both fit the same AR(1); ``'ou'`` populates
        ``theta`` as the headline speed, ``'ar1'`` emphasises ``phi``.  The
        ``half_life`` value is identical for a given ``dt``.
    dt : float, default 1.0
        Sampling interval used in the OU mapping.  With ``dt=1`` the half-life is
        in steps.  Must be strictly positive.
    ci : bool, default True
        If ``True``, compute a confidence interval for ``half_life`` via the
        stationary block bootstrap.
    ci_method : {'basic', 'percentile'}, default 'basic'
        Bootstrap interval rule.  Both rules bootstrap the AR(1) coefficient
        ``phi`` and map the CI *endpoints* through the monotonic transform
        ``half_life = -ln(2)/ln(phi)`` (quantiles are equivariant under a strictly
        increasing transform, so this respects the right-skew exactly — unlike
        bootstrapping the half-life directly and then taking quantiles).
        ``'basic'`` (the default) additionally **bias-corrects**: block resampling
        attenuates ``phi`` toward 0 (severing serial dependence at block
        boundaries), biasing the half-life downward — the more so the closer
        ``phi`` is to 1 — so the raw percentile interval systematically
        *under-covers* the truth on the high side.  ``'basic'`` recentres the
        bootstrap ``phi`` distribution on the point estimate before taking
        quantiles, giving honest coverage.  ``'percentile'`` returns the raw
        ``(alpha/2, 1-alpha/2)`` quantiles of ``phi`` (transformed) for users who
        prefer it.
    alpha : float, default 0.05
        Significance level for the CI (returns a ``1 - alpha`` interval).
    n_resamples : int, default 1000
        Number of block-bootstrap resamples for the CI.
    block_length : int, optional
        Mean block length for the bootstrap.  Defaults to the inference
        module's ``n^(1/3)`` rule-of-thumb.
    rng : np.random.Generator or int or None, optional
        Random number generator or seed for reproducibility of the CI.

    Returns
    -------
    HalfLifeEstimate
        Point estimate and (optional) bootstrap CI.  For non-stationary
        (``phi >= 1``) or oscillatory (``phi <= 0``) series, ``half_life`` and
        ``theta`` are ``None`` and ``is_mean_reverting`` is ``False`` — *not* an
        error.

    Raises
    ------
    InsufficientDataError
        If fewer than 5 observations are supplied (an AR(1) on <4 lagged pairs
        is not estimable).
    ConfigurationError
        If ``method`` is unknown, ``dt`` is not strictly positive, ``alpha`` is
        outside ``(0, 1)``, or the series contains non-finite values.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> # Simulate AR(1) with phi=0.5 (half-life ~= 1 step).
    >>> n, phi = 600, 0.5
    >>> x = np.empty(n)
    >>> x[0] = 0.0
    >>> eps = rng.standard_normal(n)
    >>> for t in range(1, n):
    ...     x[t] = phi * x[t - 1] + eps[t]
    >>> est = estimate_half_life(x, rng=0)
    >>> est.is_mean_reverting
    True
    >>> round(est.half_life)  # ~= 1 step (finite-sample estimate near the truth)
    1
    """
    valid_methods = ("ar1", "ou")
    if method not in valid_methods:
        raise ConfigurationError(
            f"method must be one of {valid_methods!r}, got {method!r}.",
            parameter="method",
        )
    valid_ci_methods = ("basic", "percentile")
    if ci_method not in valid_ci_methods:
        raise ConfigurationError(
            f"ci_method must be one of {valid_ci_methods!r}, got {ci_method!r}.",
            parameter="ci_method",
        )
    if not dt > 0.0:
        raise ConfigurationError(
            f"dt must be strictly positive, got {dt}.",
            parameter="dt",
        )
    if not 0.0 < alpha < 1.0:
        raise ConfigurationError(
            f"alpha must be strictly between 0 and 1, got {alpha}.",
            parameter="alpha",
        )

    arr = np.asarray(series, dtype=float).ravel()
    n = arr.size

    if n < _MIN_OBS:
        raise InsufficientDataError(
            "estimate_half_life requires at least 5 observations.",
            required=_MIN_OBS,
            actual=n,
        )

    if not np.all(np.isfinite(arr)):
        n_bad = int(np.sum(~np.isfinite(arr)))
        raise ConfigurationError(
            f"series contains {n_bad} non-finite value(s) (NaN or inf); "
            "drop or impute them before calling estimate_half_life.",
            parameter="series",
        )

    phi, _intercept, long_run_mean, sigma = _fit_ar1(arr)
    half_life = _half_life_from_phi(phi, dt)
    is_mean_reverting = 0.0 < phi < 1.0
    theta = float(-math.log(phi) / dt) if is_mean_reverting else None

    ci_bounds: tuple[float, float] | None = None
    if ci and half_life is not None:
        ci_bounds = _bootstrap_half_life_ci(
            arr,
            dt=dt,
            ci_method=ci_method,
            alpha=alpha,
            n_resamples=n_resamples,
            block_length=block_length,
            rng=rng,
        )

    return HalfLifeEstimate(
        half_life=half_life,
        phi=phi,
        theta=theta,
        long_run_mean=long_run_mean,
        sigma=sigma,
        is_mean_reverting=is_mean_reverting,
        n=n,
        ci=ci_bounds,
        method=method,
        dt=dt,
        ci_method=ci_method,
    )


def _bootstrap_half_life_ci(
    arr: np.ndarray,
    *,
    dt: float,
    ci_method: str,
    alpha: float,
    n_resamples: int,
    block_length: int | None,
    rng: np.random.Generator | int | None,
) -> tuple[float, float] | None:
    """
    Block-bootstrap CI for the half-life via the AR(1) coefficient ``phi``.

    The half-life transform ``half_life = -ln(2)/ln(phi)`` is strongly nonlinear
    and right-skewed: a small change in ``phi`` near 1 produces a large change in
    half-life.  Bootstrapping the half-life *directly* and then taking quantiles
    therefore mixes the sampling variation of ``phi`` with the curvature of the
    transform, yielding intervals that mis-cover the skew.  Instead we bootstrap
    ``phi`` and map the CI **endpoints** through the monotonic transform: because
    ``phi -> half_life`` is strictly increasing on ``(0, 1)``, quantiles are
    equivariant under it, so transforming the endpoints respects the right-skew
    exactly.

    The series is resampled in serial-dependence-preserving blocks and the AR(1)
    is refit on each resample to obtain a bootstrap distribution of ``phi``.
    Resamples that are non-mean-reverting (``phi`` outside ``(0, 1)``) carry no
    finite half-life and are dropped before forming the interval; if none
    survive, returns ``None``.

    Two interval rules are supported, both mapped through the transform:

    - ``'percentile'``: the raw ``(alpha/2, 1-alpha/2)`` quantiles of the
      bootstrap ``phi`` distribution.
    - ``'basic'`` (bias-corrected, default): the block bootstrap *attenuates* the
      AR(1) coefficient — each resample severs serial dependence at block
      boundaries, biasing ``phi`` (and hence the half-life) downward, the more so
      the closer ``phi`` is to 1.  We estimate that bias as
      ``mean(boot_phi) - phi_hat`` and recentre the bootstrap ``phi`` distribution
      on ``phi_hat`` before taking quantiles, then transform.  This corrects the
      systematic downward bias and restores honest coverage without arbitrarily
      widening the interval.

    Endpoints are mapped through the transform after clamping ``phi`` strictly
    inside ``(0, 1)`` (so ``ln(phi)`` is finite), and the resulting pair is
    sorted so the interval is ordered and positive.
    """

    def _phi_stat(resample: np.ndarray) -> float:
        phi_b, _c, _mu, _s = _fit_ar1(resample)
        # Only mean-reverting resamples carry a finite half-life; mark the rest
        # NaN so they are dropped before forming the interval.
        return phi_b if 0.0 < phi_b < 1.0 else math.nan

    boot_phi = stationary_block_bootstrap(
        arr,
        _phi_stat,
        n_resamples=n_resamples,
        block_length=block_length,
        rng=rng,
    )

    finite = boot_phi[np.isfinite(boot_phi)]
    if finite.size == 0:
        return None

    if ci_method == "basic":
        # Recentre on phi_hat to remove the block-bootstrap downward bias in phi.
        phi_hat, _c, _mu, _s = _fit_ar1(arr)
        bias = float(finite.mean()) - phi_hat
        finite = finite - bias

    phi_lo = float(np.percentile(finite, 100.0 * alpha / 2.0))
    phi_hi = float(np.percentile(finite, 100.0 * (1.0 - alpha / 2.0)))

    # Map the phi endpoints through the monotonic half-life transform.  Clamp
    # strictly inside (0, 1) so ln(phi) is finite even after recentring.
    eps = 1e-12
    endpoints: list[float] = []
    for phi_endpoint in (phi_lo, phi_hi):
        phi_clamped = min(max(phi_endpoint, eps), 1.0 - eps)
        hl = _half_life_from_phi(phi_clamped, dt)
        # phi_clamped is in (0, 1), so _half_life_from_phi is never None here.
        endpoints.append(float(hl))  # type: ignore[arg-type]

    lo, hi = sorted(endpoints)
    return lo, hi


def _half_life_record(target: str, est: HalfLifeEstimate) -> dict:
    ci_low, ci_high = est.ci if est.ci is not None else (np.nan, np.nan)
    return {
        "target_period": target,
        "n": est.n,
        "phi": est.phi,
        "theta": est.theta if est.theta is not None else np.nan,
        "half_life": est.half_life if est.half_life is not None else np.nan,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "long_run_mean": est.long_run_mean,
        "sigma": est.sigma,
        "is_mean_reverting": est.is_mean_reverting,
        "method": est.method,
    }


def _half_life_by_series(
    df: pd.DataFrame,
    *,
    value_col: str,
    method: Literal["ar1", "ou"],
    dt: float,
    min_obs: int,
    ci: bool,
    ci_method: Literal["basic", "percentile"],
    alpha: float,
    n_resamples: int,
    block_length: int | None,
    rng: np.random.Generator | int | None,
    as_frame: bool,
) -> pd.DataFrame | dict[tuple[str, str], HalfLifeEstimate]:
    """Half-life inside each ``(group, target_period)`` series."""
    rng_obj = np.random.default_rng(rng)
    labelled = df.assign(
        _group=df["group"].astype(str),
        _target=df["target_period"].astype(str),
    )
    found: list[tuple[str, str, HalfLifeEstimate]] = []
    for group_name, target in (
        labelled[["_group", "_target"]]
        .drop_duplicates()
        .sort_values(["_group", "_target"])
        .itertuples(index=False)
    ):
        sub = labelled[
            (labelled["_group"] == group_name) & (labelled["_target"] == target)
        ].sort_values("observation_date")
        values = sub[value_col].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size < min_obs:
            continue
        child = np.random.default_rng(rng_obj.integers(0, 2**63 - 1))
        found.append(
            (
                str(group_name),
                str(target),
                estimate_half_life(
                    values,
                    method=method,
                    dt=dt,
                    ci=ci,
                    ci_method=ci_method,
                    alpha=alpha,
                    n_resamples=n_resamples,
                    block_length=block_length,
                    rng=child,
                ),
            )
        )

    if not found:
        raise InsufficientDataError(
            "No series has enough observations to estimate a half-life.",
            required=min_obs,
            actual=0,
        )

    if not as_frame:
        return {(group_name, target): est for group_name, target, est in found}

    records = []
    for group_name, target, est in found:
        row = _half_life_record(target, est)
        row = {"group": group_name, **row}
        records.append(row)
    return (
        pd.DataFrame.from_records(records)
        .sort_values(["group", "target_period"])
        .reset_index(drop=True)
    )


def half_life_by_target(
    panel: DivergencePanel,
    *,
    value_col: str = "divergence",
    method: Literal["ar1", "ou"] = "ar1",
    dt: float = 1.0,
    min_obs: int = _MIN_OBS,
    ci: bool = True,
    ci_method: Literal["basic", "percentile"] = "basic",
    alpha: float = 0.05,
    n_resamples: int = 1000,
    block_length: int | None = None,
    rng: np.random.Generator | int | None = None,
    as_frame: bool = True,
    as_of: str | pd.Timestamp | None = None,
) -> (
    pd.DataFrame | dict[str, HalfLifeEstimate] | dict[tuple[str, str], HalfLifeEstimate]
):
    """
    Estimate the half-life of mean reversion per target period.

    Groups the panel by ``target_period`` and, for each group with at least
    ``min_obs`` observations, fits an AR(1) on the time-ordered ``value_col`` and
    reports the half-life.  The panel is **not** mutated.

    Diagnostic only — characterises decay speed per settlement month; it does not
    rank, size, or signal trades.

    Parameters
    ----------
    panel : DivergencePanel
        Source panel.  Read only.
    value_col : str, default 'divergence'
        Column whose mean-reversion speed is estimated.
    method : {'ar1', 'ou'}, default 'ar1'
        Parameterisation passed through to :func:`estimate_half_life`.
    dt : float, default 1.0
        Sampling interval for the OU mapping.
    min_obs : int, default 5
        Target periods with fewer rows are skipped (cannot fit an AR(1)).
    ci : bool, default True
        Whether to compute a bootstrap CI for each group.
    ci_method : {'basic', 'percentile'}, default 'basic'
        Bootstrap interval rule (see :func:`estimate_half_life`).
    alpha : float, default 0.05
        CI significance level.
    n_resamples : int, default 1000
        Bootstrap resamples per group.
    block_length : int, optional
        Mean block length for the bootstrap.
    rng : np.random.Generator or int or None, optional
        Seed/generator.  A fresh child generator is spawned per group so results
        are reproducible *and* independent across groups for a fixed seed.
    as_frame : bool, default True
        If ``True`` return a tidy :class:`pandas.DataFrame`; if ``False`` return
        a ``dict`` mapping ``target_period -> HalfLifeEstimate``.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pandas.DataFrame or dict[str, HalfLifeEstimate]
        When ``as_frame`` is ``True``, one row per qualifying target period with
        columns ``target_period``, ``n``, ``phi``, ``theta``, ``half_life``,
        ``ci_low``, ``ci_high``, ``long_run_mean``, ``sigma``,
        ``is_mean_reverting``, ``method``.  Otherwise a dict of estimates.
        A panel with more than one ``group`` is estimated inside each series:
        the frame gains a leading ``group`` column, and the dict is keyed by
        ``(group, target_period)``. One group, or no ``group`` column, is
        unchanged.

    Raises
    ------
    ConfigurationError
        If ``value_col`` is not present in the panel.
    InsufficientDataError
        If no target period has at least ``min_obs`` observations.

    Examples
    --------
    >>> # df is a valid DivergencePanel DataFrame
    >>> from py_signals.core.divergence_panel import DivergencePanel
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for tp in ("2025-03", "2025-06"):
    ...     x = 0.0
    ...     for h in range(20, 0, -1):
    ...         x = 0.5 * x + float(rng.standard_normal())
    ...         rows.append({
    ...             "observation_date": pd.Timestamp("2024-01-01")
    ...                 + pd.offsets.MonthBegin(20 - h),
    ...             "target_period": tp, "relative_horizon": h,
    ...             "fundamental_value": x, "forward_value": 0.0,
    ...             "divergence": x, "data_vintage": pd.Timestamp("2024-01-01"),
    ...             "settlement_value": np.nan,
    ...         })
    >>> panel = DivergencePanel.from_dataframe(pd.DataFrame(rows))
    >>> result = half_life_by_target(panel, rng=0)
    >>> sorted(result["target_period"].tolist())
    ['2025-03', '2025-06']
    """
    panel = _apply_as_of(panel, as_of)
    import pandas as pd

    if value_col not in panel.to_dataframe().columns:
        raise ConfigurationError(
            f"Column '{value_col}' not found in panel.",
            parameter="value_col",
        )

    df = panel.to_dataframe()

    if _has_multiple_groups(df):
        return _half_life_by_series(
            df,
            value_col=value_col,
            method=method,
            dt=dt,
            min_obs=min_obs,
            ci=ci,
            ci_method=ci_method,
            alpha=alpha,
            n_resamples=n_resamples,
            block_length=block_length,
            rng=rng,
            as_frame=as_frame,
        )

    estimates: dict[str, HalfLifeEstimate] = {}
    rng_obj = np.random.default_rng(rng)

    for target in sorted(df["target_period"].unique().tolist()):
        group = df[df["target_period"] == target].sort_values("observation_date")
        values = group[value_col].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if values.size < min_obs:
            continue

        # Spawn an independent child generator so per-group CIs are reproducible
        # for a fixed parent seed without sharing draw state across groups.
        child = np.random.default_rng(rng_obj.integers(0, 2**63 - 1))
        estimates[str(target)] = estimate_half_life(
            values,
            method=method,
            dt=dt,
            ci=ci,
            ci_method=ci_method,
            alpha=alpha,
            n_resamples=n_resamples,
            block_length=block_length,
            rng=child,
        )

    if not estimates:
        raise InsufficientDataError(
            "No target period has enough observations to estimate a half-life.",
            required=min_obs,
            actual=0,
        )

    if not as_frame:
        return estimates

    records = []
    for target, est in estimates.items():
        ci_low, ci_high = est.ci if est.ci is not None else (np.nan, np.nan)
        records.append(
            {
                "target_period": target,
                "n": est.n,
                "phi": est.phi,
                "theta": est.theta if est.theta is not None else np.nan,
                "half_life": est.half_life if est.half_life is not None else np.nan,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "long_run_mean": est.long_run_mean,
                "sigma": est.sigma,
                "is_mean_reverting": est.is_mean_reverting,
                "method": est.method,
            }
        )

    return (
        pd.DataFrame.from_records(records)
        .sort_values("target_period")
        .reset_index(drop=True)
    )
