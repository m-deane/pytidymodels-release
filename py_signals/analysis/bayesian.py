"""
Beta-Binomial Bayesian updating for convergence probability estimation.

This module provides three layers of Bayesian / frequentist diagnostics for the
convergence question:

1. :func:`posterior_convergence_probability` — a single, *pooled* Beta-Binomial
   posterior that treats every completed cohort as one i.i.d. Bernoulli trial
   under a shared convergence rate ``p``.
2. :func:`hierarchical_convergence_probability` — a *partial-pooling*
   (empirical-Bayes) Beta-Binomial model that treats cohorts as **exchangeable**
   rather than identical, propagating between-cohort heterogeneity into a wider
   posterior-predictive interval for a new cohort.
3. :func:`calibration_report` — a frequentist reliability diagnostic that checks
   whether predicted convergence probabilities are well calibrated against
   realised outcomes (Brier score + expected calibration error).

These are **diagnostics**, not trade generators: they quantify and qualify the
uncertainty in a convergence claim, they do not emit positions.

Threshold units
---------------
The ``convergence_threshold`` parameter in this module is **RELATIVE** — a
dimensionless fraction in ``(0, 1)`` applied multiplicatively to the entry-horizon
divergence: a cohort "converged" when
``|divergence_at_settlement| <= convergence_threshold * |divergence_at_horizon|``.

Prefer the explicit alias ``relative_threshold=`` when calling
:func:`posterior_convergence_probability` (same meaning; clearer than the shared
name). This is *different* from :mod:`py_signals.analysis.convergence`, whose
``convergence_threshold`` / preferred alias ``absolute_threshold`` is an
**ABSOLUTE** divergence threshold in panel units (e.g. $/unit): there a cohort
converged when ``|divergence_at_settlement| < threshold``. Do not assume the two
thresholds are interchangeable.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from py_signals.exceptions import ConfigurationError, InsufficientDataError
from py_signals.utils.validation import _apply_as_of

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


@dataclass
class BetaPosterior:
    """
    Beta posterior over convergence probability after observing historical cohorts.

    The conjugate Beta-Binomial model:
      prior:      P(p) ~ Beta(prior_alpha, prior_beta)
      likelihood: k successes in n trials
      posterior:  P(p|data) ~ Beta(prior_alpha + k, prior_beta + (n - k))

    This is the **fully pooled** model: every cohort is assumed to share the *same*
    convergence rate ``p`` (i.i.d. Bernoulli trials). When cohorts genuinely differ
    this understates uncertainty; see :class:`HierarchicalPosterior` /
    :func:`hierarchical_convergence_probability` for the partial-pooling alternative.

    Attributes
    ----------
    alpha : float
        Posterior alpha = prior_alpha + observed successes.
    beta_param : float
        Posterior beta = prior_beta + observed failures.
    n_observations : int
        Number of complete historical cohorts used for the update.
    horizon : int
        Relative horizon this posterior applies to.
    n_censored : int
        Cohorts skipped because they lacked an M+0 / settlement print or had
        a near-zero entry divergence (not a real convergence trial).
    """

    alpha: float
    beta_param: float
    n_observations: int
    horizon: int
    n_censored: int = 0

    @property
    def mean(self) -> float:
        """Posterior mean = alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta_param)

    @property
    def mode(self) -> float | None:
        """Posterior mode = (alpha-1) / (alpha+beta-2), or None if alpha<=1 or beta<=1."""
        if self.alpha > 1 and self.beta_param > 1:
            return (self.alpha - 1) / (self.alpha + self.beta_param - 2)
        return None

    @property
    def variance(self) -> float:
        """Posterior variance."""
        a, b = self.alpha, self.beta_param
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def credible_interval(self, coverage: float = 0.95) -> tuple[float, float]:
        """
        Equal-tailed credible interval using the Beta quantile function.

        Parameters
        ----------
        coverage : float, default 0.95
            Probability mass inside the interval (e.g. 0.95 for 95% CI).

        Returns
        -------
        tuple[float, float]
            (lower, upper) bounds of the credible interval.

        Raises
        ------
        ImportError
            If scipy is not installed.
        """
        try:
            from scipy.stats import beta as scipy_beta
        except ImportError as exc:
            raise ImportError(
                "scipy is required for credible_interval(). "
                "Install it with: pip install scipy"
            ) from exc

        tail = (1.0 - coverage) / 2.0
        lower = float(scipy_beta.ppf(tail, self.alpha, self.beta_param))
        upper = float(scipy_beta.ppf(1.0 - tail, self.alpha, self.beta_param))
        return lower, upper

    def probability_above(self, threshold: float) -> float:
        """
        P(p > threshold) under the posterior.

        Parameters
        ----------
        threshold : float
            Probability threshold (0-1).

        Returns
        -------
        float
            Posterior probability that the true convergence rate exceeds threshold.

        Raises
        ------
        ImportError
            If scipy is not installed.
        """
        try:
            from scipy.stats import beta as scipy_beta
        except ImportError as exc:
            raise ImportError(
                "scipy is required for probability_above(). "
                "Install it with: pip install scipy"
            ) from exc

        return float(scipy_beta.sf(threshold, self.alpha, self.beta_param))

    def to_dict(self) -> dict:
        """Serialise to plain dict."""
        return {
            "alpha": self.alpha,
            "beta_param": self.beta_param,
            "n_observations": self.n_observations,
            "horizon": self.horizon,
            "n_censored": self.n_censored,
            "mean": self.mean,
            "mode": self.mode,
            "variance": self.variance,
        }

    def __repr__(self) -> str:
        return (
            f"BetaPosterior(horizon=M+{self.horizon}, n={self.n_observations}, "
            f"mean={self.mean:.3f}, alpha={self.alpha:.1f}, beta={self.beta_param:.1f})"
        )


def posterior_convergence_probability(
    panel: DivergencePanel,
    horizon: int,
    *,
    convergence_threshold: float = 0.5,
    relative_threshold: float | None = None,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    min_observations: int = 5,
    as_of: str | pd.Timestamp | None = None,
) -> BetaPosterior:
    """
    Compute a Beta posterior over convergence probability at a given horizon.

    For each *complete* historical cohort that has an observation at ``horizon``,
    determines whether the absolute divergence reduced to ≤ the relative threshold
    × |divergence_at_horizon| by true settlement (M+0). Cohorts without an M+0
    observation, and cohorts whose entry divergence is numerically zero, are
    **censored** (excluded from ``n``) rather than scored as successes.

    .. note::
        This is the **fully pooled** estimator: every cohort contributes one
        Bernoulli trial to a *single* shared Beta posterior, i.e. it assumes the
        cohorts are i.i.d. draws from one common convergence rate. If cohorts
        genuinely differ (regime shifts, seasonality), this *understates*
        uncertainty and produces over-tight credible intervals. Use
        :func:`hierarchical_convergence_probability` to relax the i.i.d.
        assumption to mere *exchangeability* and propagate between-cohort
        variance into the interval.

    Threshold units
    ---------------
    ``convergence_threshold`` / ``relative_threshold`` here is **RELATIVE** (a
    dimensionless fraction). This differs from
    :mod:`py_signals.analysis.convergence`, where ``convergence_threshold`` /
    ``absolute_threshold`` is **ABSOLUTE** (in divergence units).

    Parameters
    ----------
    panel : DivergencePanel
        Full panel (should span multiple completed cohorts for a meaningful update).
    horizon : int
        Relative horizon to evaluate (e.g. 3 for M+3).
    convergence_threshold : float, default 0.5
        Relative fraction in (0, 1). Prefer ``relative_threshold=`` for clarity.
    relative_threshold : float, optional
        Preferred alias for ``convergence_threshold``. When provided, overrides
        ``convergence_threshold``.
    prior_alpha : float, default 1.0
        Prior pseudo-successes (uniform Bayes prior with both params = 1).
    prior_beta : float, default 1.0
        Prior pseudo-failures.
    min_observations : int, default 5
        Minimum number of complete cohorts with data at ``horizon`` required
        before raising :class:`~py_signals.exceptions.InsufficientDataError`.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    BetaPosterior
        Posterior distribution over convergence probability at this horizon.

    Raises
    ------
    InsufficientDataError
        If fewer than ``min_observations`` complete cohorts have data at ``horizon``.
    ValueError
        If the relative threshold is not in (0, 1).

    Examples
    --------
    >>> posterior = posterior_convergence_probability(panel, horizon=3)
    >>> posterior.mean
    0.72
    >>> lower, upper = posterior.credible_interval(0.90)
    >>> print(f"90% CI: [{lower:.2f}, {upper:.2f}]")
    90% CI: [0.52, 0.88]
    """
    panel = _apply_as_of(panel, as_of)
    if relative_threshold is not None:
        convergence_threshold = relative_threshold
    if not (0.0 < convergence_threshold < 1.0):
        raise ValueError(
            f"relative_threshold/convergence_threshold must be in (0, 1), "
            f"got {convergence_threshold}"
        )
    if prior_alpha <= 0 or prior_beta <= 0:
        raise ValueError("prior_alpha and prior_beta must be positive")

    cohorts = panel.as_cohorts()
    complete_cohorts = cohorts.filter_complete()

    trials = collect_convergence_trials(
        complete_cohorts, horizon, convergence_threshold
    )
    usable = [t for t in trials if t.success is not None]
    n_censored = sum(1 for t in trials if t.success is None)
    n_usable = len(usable)
    successes = sum(1 for t in usable if t.success)

    if n_usable < min_observations and complete_cohorts.n_cohorts > 0:
        # is_complete accepts any row with relative_horizon <= 0; the Bayesian
        # trial needs the M+0 (relative_horizon == 0) row itself. Name
        # that mismatch instead of the generic "too few cohorts" message.
        n_with_m0 = sum(1 for c in complete_cohorts if 0 in c.horizons)
        if n_with_m0 == 0:
            raise InsufficientDataError(
                f"{complete_cohorts.n_cohorts} cohorts have settlement_value but "
                "none has a relative_horizon==0 row",
                required=min_observations,
                actual=n_usable,
            )

    if n_usable < min_observations:
        raise InsufficientDataError(
            f"posterior_convergence_probability() found only {n_usable} complete cohort(s) "
            f"with an M+0 settlement trial at horizon M+{horizon}; "
            f"need at least {min_observations}. "
            "Use a panel with more historical data or lower min_observations.",
            required=min_observations,
            actual=n_usable,
        )

    failures = n_usable - successes
    return BetaPosterior(
        alpha=prior_alpha + successes,
        beta_param=prior_beta + failures,
        n_observations=n_usable,
        horizon=horizon,
        n_censored=n_censored,
    )


_NEAR_ZERO_ENTRY = 1e-10


@dataclass(frozen=True)
class ConvergenceTrial:
    """One complete-cohort Bernoulli trial, or a censored skip."""

    target_period: str
    success: bool | None
    reason: str


def collect_convergence_trials(
    cohorts,
    horizon: int,
    relative_threshold: float,
) -> list[ConvergenceTrial]:
    """Score complete cohorts at ``horizon`` against M+0 only.

    A trial is censored (``success is None``) when:

    * the cohort has no observation at ``horizon`` (``no_entry``)
    * there is no M+0 divergence (``no_settlement``) — nearer-horizon
      proxies are not used
    * ``|divergence_at_horizon|`` is numerically zero (``near_zero_entry``)
    """
    trials: list[ConvergenceTrial] = []
    for cohort in cohorts:
        target = getattr(cohort, "target_period", "?")
        div_at_h = cohort.divergence_at_horizon(horizon)
        if div_at_h is None:
            trials.append(ConvergenceTrial(target, None, "no_entry"))
            continue

        abs_entry = abs(div_at_h)
        if abs_entry < _NEAR_ZERO_ENTRY:
            trials.append(ConvergenceTrial(target, None, "near_zero_entry"))
            continue

        div_at_end = cohort.divergence_at_horizon(0)
        if div_at_end is None:
            trials.append(ConvergenceTrial(target, None, "no_settlement"))
            continue

        success = abs(div_at_end) <= relative_threshold * abs_entry
        trials.append(ConvergenceTrial(target, success, "ok"))
    return trials


# =============================================================================
# Hierarchical (partial-pooling) Beta-Binomial
# =============================================================================


@dataclass
class HierarchicalPosterior:
    """
    Hierarchical (partial-pooling) Beta-Binomial posterior over convergence.

    Model
    -----
    Each cohort ``j`` has its own latent convergence rate ``p_j`` drawn from a
    common population distribution, and the observed successes are Binomial::

        p_j        ~ Beta(alpha, beta)              (population / hyper-prior)
        k_j | p_j  ~ Binomial(n_j, p_j)             (within-cohort likelihood)

    The hyperparameters ``(alpha, beta)`` are estimated by **empirical Bayes**
    (method-of-moments on the per-cohort rates, or marginal Beta-Binomial MLE).
    Each cohort's posterior is then ``Beta(alpha + k_j, beta + n_j - k_j)`` — a
    *shrunken* estimate pulled toward the population mean by an amount that grows
    as ``n_j`` shrinks.

    Assumption relaxed
    ------------------
    The pooled :class:`BetaPosterior` assumes cohorts are **i.i.d.** (identical
    convergence rate). This model only assumes cohorts are **exchangeable** — they
    share a population distribution but may individually differ. The reported
    population credible interval is the **posterior-predictive** interval for a
    *new* cohort's rate, which propagates the between-cohort variance and is
    therefore **wider** than the naive pooled interval whenever cohorts are
    heterogeneous. When cohorts are homogeneous the between-cohort variance → 0,
    the population concentration → ∞, and this interval **reduces to ≈ the naive
    pooled interval**.

    Attributes
    ----------
    alpha : float
        Estimated population Beta shape ``alpha`` (hyperparameter).
    beta_param : float
        Estimated population Beta shape ``beta`` (hyperparameter).
    population_mean : float
        ``alpha / (alpha + beta)`` — the grand mean convergence rate.
    n_cohorts : int
        Number of cohorts contributing to the estimate.
    total_trials : int
        Sum of per-cohort trial counts.
    horizon : int
        Relative horizon this posterior applies to.
    cohort_labels : list[str]
        Identifier per cohort, aligned with ``cohort_posteriors``.
    cohort_posteriors : list[BetaPosterior]
        Per-cohort shrunken posteriors ``Beta(alpha + k_j, beta + n_j - k_j)``.
    method : str
        ``"moments"`` (empirical Bayes method-of-moments) or ``"mle"`` (marginal
        Beta-Binomial maximum likelihood).
    """

    alpha: float
    beta_param: float
    population_mean: float
    n_cohorts: int
    total_trials: int
    horizon: int
    cohort_labels: list[str] = field(default_factory=list)
    cohort_posteriors: list[BetaPosterior] = field(default_factory=list)
    method: str = "moments"

    @property
    def mean(self) -> float:
        """Alias for ``population_mean`` (duck-type with :class:`BetaPosterior`)."""
        return self.population_mean

    @property
    def concentration(self) -> float:
        """Population concentration ``alpha + beta`` (higher = more homogeneous)."""
        return self.alpha + self.beta_param

    @property
    def population_variance(self) -> float:
        """Variance of the population Beta(alpha, beta) (between-cohort variance)."""
        a, b = self.alpha, self.beta_param
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def credible_interval(self, coverage: float = 0.95) -> tuple[float, float]:
        """
        Posterior-predictive credible interval for a **new** cohort's rate.

        This uses the estimated population ``Beta(alpha, beta)`` directly — i.e. the
        predictive distribution of the convergence rate of an as-yet-unseen
        exchangeable cohort. It is wider than the pooled interval under
        heterogeneity because it carries the between-cohort variance.

        Parameters
        ----------
        coverage : float, default 0.95
            Probability mass inside the interval.

        Returns
        -------
        tuple[float, float]
            (lower, upper) bounds.

        Raises
        ------
        ImportError
            If scipy is not installed.
        """
        try:
            from scipy.stats import beta as scipy_beta
        except ImportError as exc:
            raise ImportError(
                "scipy is required for credible_interval(). "
                "Install it with: pip install scipy"
            ) from exc

        tail = (1.0 - coverage) / 2.0
        lower = float(scipy_beta.ppf(tail, self.alpha, self.beta_param))
        upper = float(scipy_beta.ppf(1.0 - tail, self.alpha, self.beta_param))
        return lower, upper

    def to_dict(self) -> dict:
        """Serialise to plain dict (per-cohort posteriors collapsed to dicts)."""
        return {
            "alpha": self.alpha,
            "beta_param": self.beta_param,
            "population_mean": self.population_mean,
            "population_variance": self.population_variance,
            "concentration": self.concentration,
            "n_cohorts": self.n_cohorts,
            "total_trials": self.total_trials,
            "horizon": self.horizon,
            "method": self.method,
            "cohort_labels": list(self.cohort_labels),
            "cohort_posteriors": [p.to_dict() for p in self.cohort_posteriors],
        }

    def __repr__(self) -> str:
        return (
            f"HierarchicalPosterior(horizon=M+{self.horizon}, "
            f"n_cohorts={self.n_cohorts}, pop_mean={self.population_mean:.3f}, "
            f"alpha={self.alpha:.2f}, beta={self.beta_param:.2f}, "
            f"concentration={self.concentration:.1f}, method='{self.method}')"
        )


def _estimate_hyperparams_moments(
    rates: np.ndarray,
    trials: np.ndarray,
) -> tuple[float, float]:
    """
    Empirical-Bayes method-of-moments estimate of population Beta(alpha, beta).

    Matches the mean and (weighted) variance of the per-cohort rates to the
    moments of a Beta distribution. Robust and closed-form. Returns a large
    concentration (near-degenerate Beta at the grand mean) when the observed
    between-cohort variance is at or below the level explainable by sampling
    noise alone (i.e. cohorts are homogeneous) **and** each cohort has multiple
    trials.

    When every cohort has exactly one trial (Bernoulli ``n_j = 1``), the MoM
    excess-variance estimator is **unidentified**: the binomial sampling variance
    equals the Bernoulli population variance, so ``between_var`` is always ≤ 0
    even under genuine heterogeneity. In that case a weak Uniform-strength
    concentration (``alpha + beta = 2``) is used instead of a near-degenerate
    collapse, and callers should prefer multi-trial cohorts or ``method="mle"``.
    """
    import warnings

    # Pooled grand mean weighted by trial counts (the population mean estimate).
    total_trials = float(trials.sum())
    mean = float((rates * trials).sum() / total_trials)

    # Guard against degenerate all-zero / all-one data: nudge mean off the boundary.
    eps = 1e-6
    mean = min(max(mean, eps), 1.0 - eps)

    # Observed between-cohort variance of the rates (sample variance, weighted).
    if len(rates) > 1:
        obs_var = float(np.average((rates - mean) ** 2, weights=trials))
    else:
        obs_var = 0.0

    # Expected sampling variance if all cohorts shared rate == mean (within-cohort
    # binomial variance averaged over cohorts). Subtract it: the *excess* variance
    # is the genuine between-cohort component.
    sampling_var = float(np.average(mean * (1.0 - mean) / trials, weights=trials))
    between_var = obs_var - sampling_var

    all_single_trial = bool(np.all(trials == 1))
    max_var = mean * (1.0 - mean)
    if between_var <= 0.0 or max_var <= 0.0:
        if all_single_trial:
            warnings.warn(
                "hierarchical_convergence_probability(method='moments') cannot "
                "identify between-cohort variance when every cohort has exactly "
                "one trial (n_j=1): the MoM excess-variance estimator collapses "
                "even under genuine heterogeneity. Using a weak Uniform-strength "
                "concentration (alpha+beta=2) so the predictive CI stays wide. "
                "Prefer multiple trials per cohort, or method='mle'.",
                UserWarning,
                stacklevel=3,
            )
            # Weak prior strength keeps CI ≥ typical pooled Beta(1+k, 1+n-k)
            # width for small samples, instead of total_trials * 1e3 collapse.
            concentration = 2.0
        else:
            # Homogeneous multi-trial cohorts: concentrate at the mean.
            concentration = max(total_trials, 1.0) * 1.0e3
    else:
        # method of moments: var = mean*(1-mean) / (alpha+beta+1)
        # => alpha+beta = mean*(1-mean)/var - 1
        between_var = min(between_var, max_var * (1.0 - 1e-9))
        concentration = max_var / between_var - 1.0
        concentration = max(concentration, 1e-6)

    alpha = mean * concentration
    beta = (1.0 - mean) * concentration
    return float(alpha), float(beta)


def _estimate_hyperparams_mle(
    successes: np.ndarray,
    trials: np.ndarray,
    init: tuple[float, float],
) -> tuple[float, float]:
    """
    Marginal Beta-Binomial maximum-likelihood estimate of population (alpha, beta).

    Maximises the sum of Beta-Binomial log-pmf over cohorts. Optimisation is run in
    the unconstrained ``log`` space of the parameters to keep them positive. Falls
    back to the method-of-moments ``init`` on optimisation failure.
    """
    try:
        from scipy.optimize import minimize
        from scipy.stats import betabinom
    except ImportError:
        return init

    succ = successes.astype(float)
    n = trials.astype(float)

    def neg_log_lik(log_params: np.ndarray) -> float:
        a, b = np.exp(log_params)
        if not np.isfinite(a) or not np.isfinite(b) or a <= 0 or b <= 0:
            return 1e18
        ll = betabinom.logpmf(succ, n, a, b)
        if not np.all(np.isfinite(ll)):
            return 1e18
        return float(-np.sum(ll))

    a0 = max(init[0], 1e-3)
    b0 = max(init[1], 1e-3)
    try:
        res = minimize(
            neg_log_lik,
            x0=np.log([a0, b0]),
            method="Nelder-Mead",
            options={"maxiter": 2000, "xatol": 1e-6, "fatol": 1e-6},
        )
    except Exception:
        return init

    if not res.success and neg_log_lik(res.x) >= neg_log_lik(np.log([a0, b0])):
        return init

    a, b = np.exp(res.x)
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
        return init
    return float(a), float(b)


def hierarchical_convergence_probability(
    successes: list[int] | np.ndarray,
    trials: list[int] | np.ndarray,
    *,
    cohort_labels: list[str] | None = None,
    horizon: int = 0,
    method: str = "moments",
    min_cohorts: int = 2,
) -> HierarchicalPosterior:
    """
    Hierarchical (partial-pooling) Beta-Binomial convergence estimation.

    Estimates a population ``Beta(alpha, beta)`` over per-cohort convergence rates
    by **empirical Bayes**, then forms shrunken per-cohort posteriors. Unlike
    :func:`posterior_convergence_probability` (which pools every cohort into a
    single Bernoulli stream and assumes the cohorts are **i.i.d.**), this estimator
    only assumes the cohorts are **exchangeable** and propagates the between-cohort
    variance into a posterior-predictive interval for a *new* cohort.

    Practical consequence
    ---------------------
    Under genuinely **heterogeneous** cohorts the returned
    :meth:`HierarchicalPosterior.credible_interval` is **wider** than the naive
    pooled interval (it no longer pretends every cohort shares one rate). Under
    **homogeneous** cohorts the between-cohort variance vanishes, the population
    concentration grows large, and the interval **reduces to ≈ the naive pooled
    interval**.

    Each element of ``successes`` / ``trials`` is one cohort: ``successes[j]``
    convergences out of ``trials[j]`` opportunities. Multiple trials per cohort
    (e.g. several horizons or sub-periods) are preferred: with
    ``trials = [1, 1, ...]`` the moments estimator **cannot** identify between-
    cohort variance and falls back to a weak Uniform-strength prior (with a
    ``UserWarning``). Use ``method="mle"`` or multi-trial cohorts for
    heterogeneity-aware intervals.

    Parameters
    ----------
    successes : list[int] or numpy.ndarray
        Per-cohort success (convergence) counts, ``0 <= successes[j] <= trials[j]``.
    trials : list[int] or numpy.ndarray
        Per-cohort trial counts, ``trials[j] >= 1``. Same length as ``successes``.
    cohort_labels : list[str], optional
        Identifiers for each cohort (e.g. target periods). Defaults to
        ``["cohort_0", "cohort_1", ...]``.
    horizon : int, default 0
        Relative horizon this estimate applies to (carried on the result for
        bookkeeping; does not affect the computation).
    method : str, default "moments"
        ``"moments"`` for empirical-Bayes method-of-moments (closed form) or
        ``"mle"`` for marginal Beta-Binomial maximum likelihood (requires scipy;
        initialised from the moments estimate and falling back to it on failure).
    min_cohorts : int, default 2
        Minimum number of cohorts required (partial pooling needs ≥ 2 groups to
        estimate between-cohort variance).

    Returns
    -------
    HierarchicalPosterior
        Population hyperparameters, posterior-predictive interval for a new cohort,
        and per-cohort shrunken posteriors.

    Raises
    ------
    InsufficientDataError
        If fewer than ``min_cohorts`` cohorts are supplied.
    ConfigurationError
        If ``successes`` / ``trials`` lengths differ, any trial count is < 1, or a
        success count is negative or exceeds its trial count.
    ValueError
        If ``method`` is not ``"moments"`` or ``"mle"``.

    Examples
    --------
    >>> # Multi-trial cohorts with genuine heterogeneity (preferred)
    >>> successes = [10, 10, 10, 10, 0, 0, 0, 0]
    >>> trials = [10, 10, 10, 10, 10, 10, 10, 10]
    >>> post = hierarchical_convergence_probability(successes, trials, horizon=3)
    >>> lo, hi = post.credible_interval(0.95)
    >>> lo < post.population_mean < hi
    True
    >>> # Single-trial flags still work but emit a UserWarning under moments
    >>> import warnings
    >>> with warnings.catch_warnings(record=True) as w:
    ...     warnings.simplefilter("always")
    ...     _ = hierarchical_convergence_probability([1, 0, 1, 0], [1, 1, 1, 1])
    ...     any("n_j=1" in str(x.message) for x in w)
    True
    """
    if method not in {"moments", "mle"}:
        raise ValueError(f"method must be 'moments' or 'mle', got {method!r}")

    succ = np.asarray(successes, dtype=float).ravel()
    n = np.asarray(trials, dtype=float).ravel()

    if succ.shape[0] != n.shape[0]:
        raise ConfigurationError(
            f"successes and trials must have equal length; got "
            f"{succ.shape[0]} and {n.shape[0]}."
        )
    if succ.shape[0] < min_cohorts:
        raise InsufficientDataError(
            f"hierarchical_convergence_probability() needs at least {min_cohorts} "
            f"cohort(s) to estimate between-cohort variance; got {succ.shape[0]}.",
            required=min_cohorts,
            actual=int(succ.shape[0]),
        )
    if np.any(n < 1):
        raise ConfigurationError("every trial count must be >= 1.")
    if np.any(succ < 0) or np.any(succ > n):
        raise ConfigurationError(
            "each success count must satisfy 0 <= successes[j] <= trials[j]."
        )

    if cohort_labels is None:
        labels = [f"cohort_{i}" for i in range(succ.shape[0])]
    else:
        if len(cohort_labels) != succ.shape[0]:
            raise ConfigurationError(
                f"cohort_labels length ({len(cohort_labels)}) must match number of "
                f"cohorts ({succ.shape[0]})."
            )
        labels = list(cohort_labels)

    rates = succ / n
    alpha, beta = _estimate_hyperparams_moments(rates, n)
    if method == "mle":
        alpha, beta = _estimate_hyperparams_mle(succ, n, init=(alpha, beta))

    population_mean = alpha / (alpha + beta)

    cohort_posteriors = [
        BetaPosterior(
            alpha=alpha + float(succ[j]),
            beta_param=beta + float(n[j] - succ[j]),
            n_observations=int(n[j]),
            horizon=horizon,
        )
        for j in range(succ.shape[0])
    ]

    return HierarchicalPosterior(
        alpha=alpha,
        beta_param=beta,
        population_mean=float(population_mean),
        n_cohorts=int(succ.shape[0]),
        total_trials=int(n.sum()),
        horizon=horizon,
        cohort_labels=labels,
        cohort_posteriors=cohort_posteriors,
        method=method,
    )


# =============================================================================
# Calibration diagnostics
# =============================================================================


@dataclass
class CalibrationReport:
    """
    Reliability / calibration diagnostic for predicted convergence probabilities.

    Compares a set of predicted probabilities against realised binary outcomes by
    binning the predictions and contrasting the mean predicted probability in each
    bin with the empirical outcome frequency. A perfectly calibrated forecaster has
    ``mean_predicted == empirical_frequency`` in every bin (points lie on the
    diagonal), ``expected_calibration_error == 0`` and a low Brier score.

    Attributes
    ----------
    bin_edges : numpy.ndarray
        Bin boundaries, length ``n_bins + 1``.
    mean_predicted : numpy.ndarray
        Mean predicted probability within each bin (``nan`` for empty bins).
    empirical_frequency : numpy.ndarray
        Observed fraction of positive outcomes within each bin (``nan`` for empty
        bins).
    bin_counts : numpy.ndarray
        Number of observations in each bin (integer counts).
    brier_score : float
        Mean squared error between predicted probabilities and outcomes,
        ``mean((p - y) ** 2)`` — lower is better, range [0, 1].
    expected_calibration_error : float
        Count-weighted mean absolute gap between ``mean_predicted`` and
        ``empirical_frequency`` over non-empty bins — lower is better, range [0, 1].
    n_observations : int
        Total number of (prediction, outcome) pairs.
    strategy : str
        Binning strategy used (``"uniform"`` or ``"quantile"``).
    """

    bin_edges: np.ndarray
    mean_predicted: np.ndarray
    empirical_frequency: np.ndarray
    bin_counts: np.ndarray
    brier_score: float
    expected_calibration_error: float
    n_observations: int
    strategy: str

    def to_frame(self):
        """
        Return the reliability table as a :class:`pandas.DataFrame`.

        Returns
        -------
        pandas.DataFrame
            Columns: ``bin_lower``, ``bin_upper``, ``mean_predicted``,
            ``empirical_frequency``, ``count``.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "bin_lower": self.bin_edges[:-1],
                "bin_upper": self.bin_edges[1:],
                "mean_predicted": self.mean_predicted,
                "empirical_frequency": self.empirical_frequency,
                "count": self.bin_counts,
            }
        )

    def to_dict(self) -> dict:
        """Serialise to plain dict with list-valued arrays."""
        return {
            "bin_edges": self.bin_edges.tolist(),
            "mean_predicted": self.mean_predicted.tolist(),
            "empirical_frequency": self.empirical_frequency.tolist(),
            "bin_counts": self.bin_counts.tolist(),
            "brier_score": self.brier_score,
            "expected_calibration_error": self.expected_calibration_error,
            "n_observations": self.n_observations,
            "strategy": self.strategy,
        }

    def __repr__(self) -> str:
        return (
            f"CalibrationReport(n={self.n_observations}, bins={len(self.bin_counts)}, "
            f"brier={self.brier_score:.4f}, ece={self.expected_calibration_error:.4f}, "
            f"strategy='{self.strategy}')"
        )


def calibration_report(
    predicted_probs: list[float] | np.ndarray,
    outcomes: list[int] | np.ndarray,
    *,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> CalibrationReport:
    """
    Build a reliability table and calibration scores for probability forecasts.

    Bins ``predicted_probs`` into ``n_bins`` groups, then for each bin reports the
    mean predicted probability, the empirical positive-outcome frequency, and the
    count. Also computes the overall Brier score and the expected calibration error
    (ECE). This is a pure-:mod:`numpy` diagnostic (no scipy / sklearn required).

    A forecaster is well calibrated when, among all cases predicted at probability
    ``q``, a fraction ≈ ``q`` actually occur — i.e. ``mean_predicted`` tracks
    ``empirical_frequency`` and ``expected_calibration_error`` ≈ 0.

    Parameters
    ----------
    predicted_probs : list[float] or numpy.ndarray
        Predicted probabilities in ``[0, 1]``.
    outcomes : list[int] or numpy.ndarray
        Realised binary outcomes (``0`` or ``1``), aligned with ``predicted_probs``.
    n_bins : int, default 10
        Number of bins.
    strategy : str, default "uniform"
        ``"uniform"`` for equal-width bins on ``[0, 1]``, or ``"quantile"`` for
        equal-count bins (edges at empirical quantiles of ``predicted_probs``).

    Returns
    -------
    CalibrationReport
        Reliability table, Brier score and expected calibration error.

    Raises
    ------
    ConfigurationError
        If lengths differ, ``n_bins < 1``, predictions fall outside ``[0, 1]``, or
        outcomes are not binary.
    InsufficientDataError
        If no observations are supplied.
    ValueError
        If ``strategy`` is not ``"uniform"`` or ``"quantile"``.

    Examples
    --------
    >>> # Perfectly calibrated forecaster: outcomes match predicted base rates.
    >>> import numpy as np
    >>> probs = np.repeat([0.1, 0.5, 0.9], 100)
    >>> rng = np.random.default_rng(0)
    >>> outcomes = (rng.random(probs.size) < probs).astype(int)
    >>> report = calibration_report(probs, outcomes, n_bins=10)
    >>> report.expected_calibration_error < 0.1
    True
    >>> 0.0 <= report.brier_score <= 1.0
    True
    """
    if strategy not in {"uniform", "quantile"}:
        raise ValueError(f"strategy must be 'uniform' or 'quantile', got {strategy!r}")

    probs = np.asarray(predicted_probs, dtype=float).ravel()
    y = np.asarray(outcomes, dtype=float).ravel()

    if probs.shape[0] != y.shape[0]:
        raise ConfigurationError(
            f"predicted_probs and outcomes must have equal length; got "
            f"{probs.shape[0]} and {y.shape[0]}."
        )
    if probs.shape[0] == 0:
        raise InsufficientDataError(
            "calibration_report() requires at least one observation.",
            required=1,
            actual=0,
        )
    try:
        n_bins = operator.index(n_bins)  # accepts numpy integers, rejects floats
    except TypeError:
        raise ConfigurationError(f"n_bins must be an integer, got {n_bins!r}.") from None
    if n_bins < 1:
        raise ConfigurationError(f"n_bins must be >= 1, got {n_bins}.")
    if not np.all(np.isfinite(probs)):
        raise ConfigurationError("predicted_probs must be finite (no NaN or inf).")
    if np.any(probs < 0.0) or np.any(probs > 1.0):
        raise ConfigurationError("predicted_probs must lie in [0, 1].")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ConfigurationError("outcomes must be binary (0 or 1).")

    # Overall Brier score.
    # Scores come from py_yardstick so the dashboard reports one calibration number.
    from py_yardstick import brier_score as _yardstick_brier

    brier_score = float(_yardstick_brier(pd.Series(y), pd.Series(probs))["value"].iloc[0])

    # Bin edges.
    if strategy == "uniform":
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:  # quantile
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_edges = np.unique(np.quantile(probs, quantiles))
        # Pin the outer edges to the full [0, 1] support for a stable table.
        bin_edges[0] = 0.0
        bin_edges[-1] = 1.0
        if bin_edges.shape[0] < 2:
            bin_edges = np.array([0.0, 1.0])

    n_actual_bins = bin_edges.shape[0] - 1

    # Assign each prediction to a bin. ``digitize`` with right=False puts an edge
    # value in the upper bin; clamp so the max prediction (==1.0) lands in the last.
    bin_idx = np.digitize(probs, bin_edges[1:-1], right=False)
    bin_idx = np.clip(bin_idx, 0, n_actual_bins - 1)

    mean_predicted = np.full(n_actual_bins, np.nan)
    empirical_frequency = np.full(n_actual_bins, np.nan)
    bin_counts = np.zeros(n_actual_bins, dtype=int)

    for b in range(n_actual_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        bin_counts[b] = count
        if count > 0:
            mean_predicted[b] = float(probs[mask].mean())
            empirical_frequency[b] = float(y[mask].mean())

    # Expected calibration error: count-weighted mean |conf - acc| over filled bins.
    filled = bin_counts > 0
    if filled.any():
        weights = bin_counts[filled] / bin_counts[filled].sum()
        gaps = np.abs(mean_predicted[filled] - empirical_frequency[filled])
        expected_calibration_error = float(np.sum(weights * gaps))
    else:
        expected_calibration_error = 0.0
    if strategy == "uniform":
        from py_yardstick import expected_calibration_error as _yardstick_ece

        expected_calibration_error = float(
            _yardstick_ece(pd.Series(y), pd.Series(probs), n_bins=n_bins)["value"].iloc[0]
        )

    return CalibrationReport(
        bin_edges=bin_edges,
        mean_predicted=mean_predicted,
        empirical_frequency=empirical_frequency,
        bin_counts=bin_counts,
        brier_score=brier_score,
        expected_calibration_error=expected_calibration_error,
        n_observations=int(probs.shape[0]),
        strategy=strategy,
    )
