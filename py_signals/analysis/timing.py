"""
Timing analysis for optimal entry/exit horizons.

Provides tools to determine the best horizons for entering and exiting
divergence trades based on risk-adjusted convergence metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import stats

from py_signals.exceptions import ConfigurationError, InsufficientDataError
from py_signals.utils.horizon import horizon_to_label
from py_signals.utils.validation import _apply_as_of

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


class TimingObjective(Enum):
    """Objective function for timing optimization."""

    CONVERGENCE_RATIO = "convergence_ratio"  # Risk-adjusted convergence (mean/std)
    SHARPE = "sharpe"  # Deprecated; maps to CONVERGENCE_RATIO in optimal_timing()
    RETURN = "return"  # Raw expected return
    HIT_RATE = "hit_rate"  # Probability of convergence


@dataclass(frozen=True)
class HorizonTiming:
    """
    Timing metrics for a single horizon.

    Parameters
    ----------
    horizon : int
        Relative horizon (1 = M+1, 2 = M+2, etc.)
    expected_return : float
        Expected return from convergence at this horizon
    return_std : float
        Standard deviation of returns
    sharpe_ratio : float
        Risk-adjusted return (return / std)
    hit_rate : float
        Historical success rate (% of cohorts that converged)
    expected_convergence_days : float
        Expected (mean) days until convergence from this horizon, computed from
        the per-cohort horizon actually used for exit (not a global minimum).
    ci_lower : float or None
        Lower bound of the 95% confidence interval **on the expected (mean)
        convergence days** across cohorts. This is a CI on the mean, not a
        single-path prediction interval. ``None`` when the days estimate is not
        reliable (too few cohorts to form an interval); see
        ``days_estimate_reliable``.
    ci_upper : float or None
        Upper bound of the 95% confidence interval on the expected mean days, or
        ``None`` when the estimate is unreliable.
    n_observations : int
        Number of cohort observations at this horizon
    days_estimate_reliable : bool, default True
        ``False`` when there were too few cohorts (n < 2) to form a proper
        interval on the expected mean days; in that case ``ci_lower`` and
        ``ci_upper`` are ``None``.
    """

    horizon: int
    expected_return: float
    return_std: float
    convergence_ratio: float
    hit_rate: float
    expected_convergence_days: float
    ci_lower: float | None
    ci_upper: float | None
    n_observations: int
    days_estimate_reliable: bool = True

    @property
    def sharpe_ratio(self) -> float:
        """Deprecated: use convergence_ratio."""
        import warnings

        warnings.warn(
            "HorizonTiming.sharpe_ratio is deprecated; use convergence_ratio.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.convergence_ratio

    def __repr__(self) -> str:
        """Return string representation."""
        label = horizon_to_label(self.horizon)
        cr = self.convergence_ratio
        cr_str = f"{cr:.2f}" if not np.isnan(cr) else "nan"
        return (
            f"HorizonTiming({label}, convergence_ratio={cr_str}, "
            f"hit_rate={self.hit_rate:.1%})"
        )


@dataclass
class TimingAnalysis:
    """
    Analysis of optimal entry/exit timing.

    Parameters
    ----------
    best_horizon : int
        Horizon with best risk-adjusted convergence
    horizon_rankings : list[int]
        Horizons ranked by objective (best first)
    horizon_metrics : dict[int, HorizonTiming]
        Detailed metrics for each horizon
    timing_curve : pd.DataFrame
        Expected convergence rate by days before settlement
    objective : TimingObjective
        Objective function used for ranking
    """

    best_horizon: int
    horizon_rankings: list[int]
    horizon_metrics: dict[int, HorizonTiming]
    timing_curve: pd.DataFrame
    objective: TimingObjective = field(default=TimingObjective.CONVERGENCE_RATIO)

    def get_horizon(self, h: int) -> HorizonTiming:
        """
        Get timing metrics for a specific horizon.

        Parameters
        ----------
        h : int
            Horizon to retrieve

        Returns
        -------
        HorizonTiming
            Timing metrics for the horizon

        Raises
        ------
        KeyError
            If horizon not found
        """
        if h not in self.horizon_metrics:
            available = [horizon_to_label(x) for x in self.horizon_rankings]
            raise KeyError(
                f"Horizon {horizon_to_label(h)} not found. "
                f"Available: {', '.join(available)}"
            )
        return self.horizon_metrics[h]

    def summary(self) -> str:
        """
        Generate human-readable summary.

        Returns
        -------
        str
            Multi-line formatted summary
        """
        lines = [
            f"Timing Analysis (objective: {self.objective.value})",
            "=" * 60,
            f"Best horizon: {horizon_to_label(self.best_horizon)}",
            "",
            "Horizon Rankings (best to worst):",
        ]

        for rank, h in enumerate(self.horizon_rankings, 1):
            metrics = self.horizon_metrics[h]
            cr = metrics.convergence_ratio
            cr_str = f"{cr:+.2f}" if not np.isnan(cr) else "  n/a"
            if metrics.ci_lower is not None and metrics.ci_upper is not None:
                days_ci = f"[{metrics.ci_lower:.0f}-{metrics.ci_upper:.0f}]"
            else:
                days_ci = "[n/a]"
            lines.append(
                f"  {rank}. {horizon_to_label(h):4} | "
                f"Conv.Ratio: {cr_str} | "
                f"Hit Rate: {metrics.hit_rate:.1%} | "
                f"Days: {metrics.expected_convergence_days:.0f} "
                f"{days_ci}"
            )

        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with horizon timing metrics
        """
        rows = []
        for h in self.horizon_rankings:
            m = self.horizon_metrics[h]
            rows.append(
                {
                    "horizon": h,
                    "horizon_label": horizon_to_label(h),
                    "expected_return": m.expected_return,
                    "return_std": m.return_std,
                    "convergence_ratio": m.convergence_ratio,
                    "hit_rate": m.hit_rate,
                    "expected_convergence_days": m.expected_convergence_days,
                    "ci_lower": m.ci_lower,
                    "ci_upper": m.ci_upper,
                    "n_observations": m.n_observations,
                }
            )
        return pd.DataFrame(rows)

    def plot_heatmap(
        self,
        *,
        metrics: list[str] | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        backend: str | None = None,
    ) -> Any:
        """
        Plot a timing-metric heatmap for this analysis.

        Thin wrapper around
        :func:`~py_signals.visualization.heatmaps.plot_timing_heatmap`.

        Parameters
        ----------
        metrics : list[str], optional
            Metric columns to display.
        title : str, optional
            Plot title.
        figsize : tuple[float, float], optional
            Figure size.
        backend : str, optional
            ``"matplotlib"`` or ``"plotly"``.

        Returns
        -------
        Figure
            Matplotlib or plotly figure.
        """
        from py_signals.visualization.heatmaps import plot_timing_heatmap

        return plot_timing_heatmap(
            self,
            metrics=metrics,
            title=title,
            figsize=figsize,
            backend=backend,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"TimingAnalysis(best={horizon_to_label(self.best_horizon)}, "
            f"objective={self.objective.value})"
        )


@dataclass(frozen=True)
class ConvergenceEstimate:
    """
    Point estimate with confidence intervals for convergence.

    Parameters
    ----------
    point_estimate : float
        Expected convergence value
    ci_lower : float
        Lower bound of the confidence interval **on the expected (mean)
        convergence** (not a single-cohort prediction interval).
    ci_upper : float
        Upper bound of the confidence interval on the expected mean convergence.
    expected_days : float
        Expected (mean) days to convergence, computed from the per-cohort exit
        horizon actually used.
    historical_success_rate : float
        Historical probability of convergence
    n_observations : int
        Number of observations used
    days_ci_lower : float or None, default None
        Lower bound of the confidence interval on the expected mean days to
        convergence, or ``None`` when the days estimate is not reliable
        (fewer than 2 cohorts). When every cohort shares the same exit horizon
        the sample std is 0 and the interval is a legitimate point (``ci_lower
        == ci_upper == mean``), still flagged ``days_estimate_reliable=True``.
    days_ci_upper : float or None, default None
        Upper bound of the confidence interval on the expected mean days, or
        ``None`` when unreliable.
    days_estimate_reliable : bool, default True
        ``False`` when there were too few cohorts (n < 2) to form an interval on
        the expected mean days; in that case ``days_ci_lower`` and
        ``days_ci_upper`` are ``None``.
    """

    point_estimate: float
    ci_lower: float
    ci_upper: float
    expected_days: float
    historical_success_rate: float
    n_observations: int
    days_ci_lower: float | None = None
    days_ci_upper: float | None = None
    days_estimate_reliable: bool = True

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"ConvergenceEstimate({self.point_estimate:.2f} "
            f"[{self.ci_lower:.2f}, {self.ci_upper:.2f}], "
            f"success_rate={self.historical_success_rate:.1%})"
        )


def _days_ci_on_mean(
    days_arr: np.ndarray,
    confidence_level: float = 0.95,
) -> tuple[float | None, float | None, bool]:
    """
    Confidence interval on the EXPECTED (mean) days to convergence.

    Returns ``(ci_lower, ci_upper, reliable)``. With fewer than two observations
    there is no sampling distribution from which to estimate a CI on the mean, so
    ``(None, None, False)`` is returned (the days estimate is flagged unreliable)
    rather than collapsing to a degenerate zero-width ``[mean, mean]`` interval.

    With two or more observations a Student-t interval on the mean is returned.
    When every observation is identical (e.g. all cohorts share one exit horizon)
    the sample std is 0 and the interval is legitimately a point — a correct CI on
    the mean, flagged ``reliable=True``.

    Parameters
    ----------
    days_arr : np.ndarray
        Per-cohort days-to-convergence values.
    confidence_level : float, default 0.95
        Confidence level for the interval.

    Returns
    -------
    tuple[float | None, float | None, bool]
        ``(ci_lower, ci_upper, reliable)``.
    """
    n = len(days_arr)
    if n < 2:
        return None, None, False

    mean_days = float(np.mean(days_arr))
    std_days = float(np.std(days_arr, ddof=1))
    alpha = 1.0 - confidence_level
    t_critical = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    margin = t_critical * std_days / np.sqrt(n)
    ci_lower = max(0.0, mean_days - margin)
    ci_upper = mean_days + margin
    return ci_lower, ci_upper, True


def optimal_timing(
    panel: DivergencePanel,
    objective: str = "convergence_ratio",
    entry_horizons: range | list[int] | None = None,
    exit_horizons: range | list[int | str] | None = None,
    min_divergence: float = 0.0,
    transaction_cost: float = 0.0,
    min_observations: int = 10,
    risk_free_rate: float | None = None,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> TimingAnalysis:
    """
    Find optimal entry/exit horizons for divergence trades.

    Analyzes historical convergence patterns to determine which horizons
    offer the best risk-adjusted returns for entering trades.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    objective : str, default "convergence_ratio"
        Optimization objective: "convergence_ratio", "return", or "hit_rate".
        The legacy value "sharpe" is accepted but deprecated (it maps to
        "convergence_ratio").
    entry_horizons : range or list[int], optional
        Horizons to consider for entry (default: range(2, 7))
    exit_horizons : range or list[int | str], optional
        Horizons to consider for exit (default: range(1, 3)). Each element
        may be an integer or the string ``"settlement"`` (mapped to horizon 0).
    min_divergence : float, default 0.0
        Minimum absolute divergence to consider a trade
    transaction_cost : float, default 0.0
        Transaction cost as fraction of trade value
    min_observations : int, default 10
        Minimum observations required per horizon
    risk_free_rate : float, optional
        .. deprecated::
            Unused and out of scope for a signal-assessment tool. This library
            computes convergence-based risk-adjusted metrics, not discounted
            financial returns, so the risk-free rate never entered the
            computation. Passing any value emits a ``DeprecationWarning`` and has
            no effect; the parameter is retained only for backward compatibility
            and will be removed in a future release.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    TimingAnalysis
        Analysis with best horizon and rankings

    Raises
    ------
    InsufficientDataError
        If insufficient data at any horizon
    ConfigurationError
        If an invalid objective or an invalid exit-horizon string is specified,
        if no entry horizon is given, or the panel lacks a required column.
        ``ConfigurationError`` subclasses :class:`ValueError`, so existing
        ``except ValueError`` handlers continue to work.

    Examples
    --------
    >>> from py_signals.analysis import optimal_timing
    >>> timing = optimal_timing(panel, objective="convergence_ratio")
    >>> print(f"Best entry horizon: {timing.best_horizon}")
    Best entry horizon: 3
    >>> print(timing.summary())
    >>> # Using "settlement" as an exit horizon
    >>> timing = optimal_timing(panel, exit_horizons=["settlement", 1])
    """
    panel = _apply_as_of(panel, as_of)
    from py_signals.core.divergence_panel import DivergencePanel

    if not isinstance(panel, DivergencePanel):
        raise TypeError(f"Expected DivergencePanel, got {type(panel).__name__}")

    # risk_free_rate is dead: discounting is out of scope for a signal-assessment
    # tool, and it never entered the computation path. Accept it for backward
    # compatibility but warn that it is ignored.
    if risk_free_rate is not None:
        import warnings

        warnings.warn(
            "risk_free_rate is unused and out of scope for signal assessment; "
            "it has no effect and will be removed in a future release.",
            DeprecationWarning,
            stacklevel=2,
        )

    # Parse objective; treat legacy "sharpe" as "convergence_ratio"
    obj_str = objective.lower()
    if obj_str == "sharpe":
        import warnings

        warnings.warn(
            "objective='sharpe' is deprecated; use 'convergence_ratio'.",
            DeprecationWarning,
            stacklevel=2,
        )
        obj_str = "convergence_ratio"
    try:
        obj = TimingObjective(obj_str)
    except ValueError as exc:
        valid = ["convergence_ratio", "return", "hit_rate"]
        raise ConfigurationError(
            f"Invalid objective '{objective}'. Valid: {valid}",
            parameter="objective",
        ) from exc

    # Default horizons
    if entry_horizons is None:
        entry_horizons = range(2, 7)
    if exit_horizons is None:
        exit_horizons = range(1, 3)

    entry_list = list(entry_horizons)

    # Resolve exit horizons: map "settlement" -> 0
    exit_list: list[int] = []
    for eh in exit_horizons:
        if isinstance(eh, str):
            if eh.lower() == "settlement":
                exit_list.append(0)
            else:
                raise ConfigurationError(
                    f"Invalid exit horizon string '{eh}'. "
                    "Only 'settlement' is supported as a string value.",
                    parameter="exit_horizons",
                )
        else:
            exit_list.append(int(eh))

    if not entry_list:
        raise ConfigurationError(
            "At least one entry horizon must be specified",
            parameter="entry_horizons",
        )

    # Get data as DataFrame
    df = panel.to_dataframe()

    if "relative_horizon" not in df.columns:
        raise ConfigurationError(
            "Panel must have 'relative_horizon' column",
            parameter="panel",
        )

    if "divergence" not in df.columns:
        raise ConfigurationError(
            "Panel must have 'divergence' column",
            parameter="panel",
        )

    # Extract cohorts for analysis
    cohorts = panel.as_cohorts()

    # Compute metrics for each entry horizon
    horizon_metrics: dict[int, HorizonTiming] = {}

    for h in entry_list:
        # Filter to this horizon
        horizon_df = df[df["relative_horizon"] == h].copy()

        if len(horizon_df) < min_observations:
            continue

        # Apply minimum divergence filter
        if min_divergence > 0:
            horizon_df = horizon_df[horizon_df["divergence"].abs() >= min_divergence]
            if len(horizon_df) < min_observations:
                continue

        # Compute returns for each cohort at this horizon
        returns = []
        convergence_days = []

        for cohort in cohorts:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue

            # Find exit divergence (best among exit horizons) and record WHICH
            # exit horizon was actually used for this cohort. A valid exit
            # horizon is strictly less than the entry horizon, with 0
            # (settlement) always valid for any positive entry horizon.
            exit_div = None
            exit_h_used: int | None = None
            for exit_h in exit_list:
                if exit_h < h or exit_h == 0:
                    exit_d = cohort.divergence_at_horizon(exit_h)
                    if exit_d is not None:
                        exit_div = exit_d
                        exit_h_used = exit_h
                        break

            if exit_div is None:
                # Fall back to horizon 1 (or settlement value of 0.0); record the
                # horizon actually consulted so the days reflect this cohort.
                fallback_div = cohort.divergence_at_horizon(1)
                if fallback_div is not None:
                    exit_div = fallback_div
                    exit_h_used = 1
                else:
                    exit_div = 0.0
                    exit_h_used = 0  # settlement fallback

            # Return is convergence (reduction in absolute divergence)
            ret = abs(entry_div) - abs(exit_div) - transaction_cost
            returns.append(ret)

            # Convergence days from the per-cohort exit horizon actually used
            # (NOT a global min across all exit horizons, which biased the
            # estimate downward). ~21 trading days per month.
            days_to_exit = (h - exit_h_used) * 21
            convergence_days.append(days_to_exit)

        if len(returns) < min_observations:
            continue

        returns_arr = np.array(returns)
        days_arr = np.array(convergence_days)

        # Compute metrics
        expected_return = float(np.mean(returns_arr))
        return_std = (
            float(np.std(returns_arr, ddof=1)) if len(returns_arr) > 1 else np.nan
        )
        convergence_ratio = (
            (expected_return / return_std)
            if (return_std and not np.isnan(return_std) and return_std > 0)
            else np.nan
        )
        hit_rate = float(np.mean(returns_arr > 0))

        # Confidence interval ON THE EXPECTED (MEAN) convergence days. With n < 2
        # cohorts there is no sampling distribution to form an interval, so we
        # return None and flag the estimate as unreliable rather than collapsing
        # to a degenerate zero-width [mean, mean]. With n >= 2 we use a proper
        # t-interval (the same machinery as expected_convergence); if every
        # cohort shares an exit horizon the std is 0 and the t-interval is
        # legitimately a point — a correct CI on the mean, not a fabricated one.
        ci_lower, ci_upper, days_reliable = _days_ci_on_mean(days_arr)
        mean_days = float(np.mean(days_arr)) if len(days_arr) > 0 else 0.0

        horizon_metrics[h] = HorizonTiming(
            horizon=h,
            expected_return=expected_return,
            return_std=return_std,
            convergence_ratio=convergence_ratio,
            hit_rate=hit_rate,
            expected_convergence_days=mean_days,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            n_observations=len(returns),
            days_estimate_reliable=days_reliable,
        )

    if not horizon_metrics:
        raise InsufficientDataError(
            f"Insufficient data at specified horizons (min {min_observations} required)",
            required=min_observations,
            actual=0,
        )

    # Rank horizons by objective; nan convergence_ratio horizons ranked last
    def sort_key(h: int) -> float:
        m = horizon_metrics[h]
        if obj in (TimingObjective.CONVERGENCE_RATIO, TimingObjective.SHARPE):
            cr = m.convergence_ratio
            return float("inf") if np.isnan(cr) else -cr
        elif obj == TimingObjective.RETURN:
            return -m.expected_return
        else:  # HIT_RATE
            return -m.hit_rate

    horizon_rankings = sorted(horizon_metrics.keys(), key=sort_key)
    # best_horizon excludes nan-convergence_ratio entries when possible
    valid = [
        h
        for h in horizon_rankings
        if not np.isnan(horizon_metrics[h].convergence_ratio)
    ]
    best_horizon = valid[0] if valid else horizon_rankings[0]

    # Build timing curve (convergence rate by days before settlement)
    timing_curve_data = []
    for h in sorted(horizon_metrics.keys(), reverse=True):
        m = horizon_metrics[h]
        days_before = h * 21  # Approximate trading days
        timing_curve_data.append(
            {
                "days_before_settlement": days_before,
                "horizon": h,
                "expected_return": m.expected_return,
                "convergence_ratio": m.convergence_ratio,
                "hit_rate": m.hit_rate,
            }
        )

    timing_curve = pd.DataFrame(timing_curve_data)

    return TimingAnalysis(
        best_horizon=best_horizon,
        horizon_rankings=horizon_rankings,
        horizon_metrics=horizon_metrics,
        timing_curve=timing_curve,
        objective=obj,
    )


def expected_convergence(
    panel: DivergencePanel,
    entry_horizon: int,
    current_divergence: float | None = None,
    exit_horizon: int = 1,
    confidence_level: float = 0.90,
    min_observations: int = 10,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> ConvergenceEstimate:
    """
    Estimate expected convergence with confidence intervals.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    entry_horizon : int
        Current horizon at entry (months to settlement)
    current_divergence : float, optional
        Current divergence value. If None, uses panel average.
    exit_horizon : int, default 1
        Target horizon at exit (months to settlement). Must be < entry_horizon.
    confidence_level : float, default 0.90
        Confidence level for intervals
    min_observations : int, default 10
        Minimum observations required
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    ConvergenceEstimate
        Convergence estimate with confidence intervals

    Raises
    ------
    InsufficientDataError
        If insufficient historical data
    ConfigurationError
        If ``exit_horizon >= entry_horizon`` (you cannot exit at or before entry)

    Notes
    -----
    The reported interval is a **confidence interval on the expected (mean)
    convergence**, not a single-cohort prediction interval. When
    ``current_divergence`` is supplied, the historical convergence distribution is
    scaled *linearly* by ``current_divergence / historical_avg_entry``; both the
    point estimate and the interval scale by the same factor, so the interval's
    *relative* width is invariant to how extreme ``current_divergence`` is.

    Examples
    --------
    >>> estimate = expected_convergence(panel, entry_horizon=3, current_divergence=2.5)
    >>> print(f"Expected convergence: {estimate.point_estimate:.2f}")
    >>> print(f"Success probability: {estimate.historical_success_rate:.1%}")
    """
    panel = _apply_as_of(panel, as_of)
    from py_signals.core.divergence_panel import DivergencePanel

    if not isinstance(panel, DivergencePanel):
        raise TypeError(f"Expected DivergencePanel, got {type(panel).__name__}")

    if exit_horizon >= entry_horizon:
        raise ConfigurationError(
            f"exit_horizon ({exit_horizon}) must be < entry_horizon ({entry_horizon}); "
            "you cannot exit at or before the entry horizon.",
            parameter="exit_horizon",
        )

    # Get cohorts
    cohorts = panel.as_cohorts()

    # Collect historical convergence data at this horizon
    entry_divergences = []
    exit_divergences = []
    convergence_days_list = []

    for cohort in cohorts:
        entry_div = cohort.divergence_at_horizon(entry_horizon)
        if entry_div is None:
            continue

        # Get exit divergence at the specified exit horizon, falling back to
        # settlement (horizon 0). Record the exit horizon ACTUALLY used so the
        # convergence days reflect the realised exit for this cohort rather than
        # always assuming the requested exit_horizon.
        exit_h_used = exit_horizon
        exit_div = cohort.divergence_at_horizon(exit_horizon)
        if exit_div is None:
            exit_div = cohort.divergence_at_horizon(0)
            exit_h_used = 0
        if exit_div is None:
            continue

        entry_divergences.append(entry_div)
        exit_divergences.append(exit_div)
        convergence_days_list.append((entry_horizon - exit_h_used) * 21)  # Approx

    if len(entry_divergences) < min_observations:
        raise InsufficientDataError(
            f"Insufficient historical data at entry_horizon {entry_horizon}",
            required=min_observations,
            actual=len(entry_divergences),
        )

    entry_arr = np.array(entry_divergences)
    exit_arr = np.array(exit_divergences)
    days_arr = np.array(convergence_days_list)

    # Compute convergence amounts
    convergence_amounts = np.abs(entry_arr) - np.abs(exit_arr)

    # If current divergence provided, scale estimate
    if current_divergence is not None:
        # Compute convergence ratio
        historical_avg_entry = np.mean(np.abs(entry_arr))
        if historical_avg_entry > 0:
            scale_factor = abs(current_divergence) / historical_avg_entry
        else:
            scale_factor = 1.0
        scaled_convergence = convergence_amounts * scale_factor
    else:
        scaled_convergence = convergence_amounts

    # Point estimate and confidence interval
    point_estimate = float(np.mean(scaled_convergence))
    std_estimate = float(np.std(scaled_convergence, ddof=1))

    n = len(scaled_convergence)
    alpha = 1 - confidence_level
    t_critical = stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_critical * std_estimate / np.sqrt(n)

    ci_lower = point_estimate - margin
    ci_upper = point_estimate + margin

    # Expected days, with a proper CI on the EXPECTED (mean) days. With n < 2
    # there is no sampling distribution; report None + an unreliable flag rather
    # than a degenerate zero-width interval.
    expected_days = float(np.mean(days_arr))
    days_ci_lower, days_ci_upper, days_reliable = _days_ci_on_mean(
        days_arr, confidence_level=confidence_level
    )

    # Historical success rate (convergence > 0)
    success_rate = float(np.mean(convergence_amounts > 0))

    return ConvergenceEstimate(
        point_estimate=point_estimate,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        expected_days=expected_days,
        historical_success_rate=success_rate,
        n_observations=n,
        days_ci_lower=days_ci_lower,
        days_ci_upper=days_ci_upper,
        days_estimate_reliable=days_reliable,
    )
