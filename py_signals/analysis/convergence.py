"""
Convergence analysis for cohort collections.

Provides tools to analyze divergence compression patterns across multiple cohorts
at different horizons, enabling assessment of convergence dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.exceptions import ConfigurationError, InsufficientDataError
from py_signals.utils.horizon import horizon_to_label
from py_signals.utils.validation import _apply_as_of, _refuse_stacked_groups

if TYPE_CHECKING:
    from py_signals.core.cohort import CohortCollection
    from py_signals.core.divergence_panel import DivergencePanel


@dataclass(frozen=True)
class HorizonMetrics:
    """
    Convergence metrics for a single horizon across multiple cohorts.

    Aggregates divergence behavior at a specific horizon (e.g., M+2) across all
    cohorts to understand typical convergence patterns at that distance from settlement.

    Parameters
    ----------
    horizon : int
        Relative horizon (1 = M+1, 2 = M+2, etc.)
    mean_divergence : float
        Mean divergence at this horizon across all cohorts
    std_divergence : float
        Standard deviation of divergence at this horizon
    compression_rate : float or None
        Mean change in divergence from previous horizon (positive = convergence).
        None for the furthest horizon (no prior horizon to compare).
    directional_consistency : float
        Fraction of cohorts where divergence decreased from previous horizon.
        Range: [0, 1] where 1.0 = all cohorts converged, 0.0 = all diverged.
        None for the furthest horizon.
    pct_converged : float
        Percentage of **all** complete cohorts whose absolute divergence at
        settlement was below the ``convergence_threshold`` (in absolute
        divergence units, e.g. $/bbl).  This is a *settlement-level* rate
        computed once from the full cohort population and then attached
        unchanged to every horizon row — it does **not** vary by horizon.
        Range: [0, 100].
    n_observations : int
        Number of cohort observations available at this horizon

    Attributes
    ----------
    horizon : int
        The relative horizon
    mean_divergence : float
        Mean divergence
    std_divergence : float
        Standard deviation of divergence
    compression_rate : float or None
        Mean compression rate from previous horizon
    directional_consistency : float or None
        Fraction showing convergence direction
    pct_converged : float
        Percentage of all complete cohorts converged by settlement (settlement-
        level rate repeated across every horizon row — does not vary by horizon)
    n_observations : int
        Sample size at this horizon

    Examples
    --------
    >>> metrics = HorizonMetrics(
    ...     horizon=2,
    ...     mean_divergence=0.28,
    ...     std_divergence=0.12,
    ...     compression_rate=0.14,
    ...     directional_consistency=0.71,
    ...     pct_converged=85.0,
    ...     n_observations=48
    ... )
    >>> print(f"At M+2, mean divergence: ${metrics.mean_divergence:.2f}")
    At M+2, mean divergence: $0.28
    """

    horizon: int
    mean_divergence: float
    std_divergence: float
    compression_rate: float | None
    directional_consistency: float | None
    pct_converged: float
    n_observations: int

    def __repr__(self) -> str:
        """Return string representation."""
        label = horizon_to_label(self.horizon)
        return (
            f"HorizonMetrics(horizon={label}, mean_div={self.mean_divergence:.4f}, "
            f"n={self.n_observations})"
        )


class ConvergenceAnalysis:
    """
    Analysis of convergence patterns across cohorts.

    Aggregates divergence behavior across multiple cohorts to understand
    typical convergence dynamics at different horizons from settlement.

    Parameters
    ----------
    horizons : list[int]
        List of horizons analyzed (e.g., [1, 2, 3, 4, 5, 6])
    metrics : dict[int, HorizonMetrics]
        Metrics for each horizon, keyed by horizon integer
    n_cohorts : int
        Number of cohorts included in the analysis

    Attributes
    ----------
    horizons : list[int]
        Sorted list of analyzed horizons
    metrics : dict[int, HorizonMetrics]
        Metrics by horizon
    n_cohorts : int
        Total cohorts analyzed
    pct_converged : float
        Settlement-level convergence rate (``[0, 100]``), identical for every
        horizon row — use this scalar instead of reading ``pct_converged`` from
        individual :class:`HorizonMetrics` when you need the population rate.

    Examples
    --------
    >>> analysis = ConvergenceAnalysis.from_cohorts(
    ...     cohorts=cohort_collection,
    ...     horizons=range(1, 7)
    ... )
    >>> print(analysis.summary())
    Convergence Analysis: n=48 completed cohorts
    ============================================
    ...
    >>> metrics_m2 = analysis.get_horizon(2)
    >>> print(f"M+2 mean divergence: ${metrics_m2.mean_divergence:.2f}")
    M+2 mean divergence: $0.28
    """

    def __init__(
        self,
        horizons: list[int],
        metrics: dict[int, HorizonMetrics],
        n_cohorts: int,
    ) -> None:
        """
        Initialize ConvergenceAnalysis.

        Parameters
        ----------
        horizons : list[int]
            List of horizons analyzed
        metrics : dict[int, HorizonMetrics]
            Metrics for each horizon
        n_cohorts : int
            Number of cohorts included
        """
        self._horizons = sorted(horizons)
        self._metrics = metrics
        self._n_cohorts = n_cohorts

    @classmethod
    def from_cohorts(
        cls,
        cohorts: CohortCollection,
        horizons: range = range(1, 7),
        convergence_threshold: float = 0.5,
    ) -> ConvergenceAnalysis:
        """
        Create ConvergenceAnalysis from a CohortCollection.

        Aggregates divergence behavior across cohorts to compute metrics at each
        horizon. Only uses complete cohorts (those that have reached settlement).

        Parameters
        ----------
        cohorts : CohortCollection
            Collection of cohorts to analyze
        horizons : range, default range(1, 7)
            Horizons to analyze (default: M+1 through M+6)
            Each horizon's ``compression_rate`` and
            ``directional_consistency`` compare it with the nearest further
            requested horizon that has data, so the furthest horizon has
            none. Settlement is horizon 0 and is excluded by the default; to
            measure entry horizon ``h`` to settlement pass ``[h, 0]`` and read
            the horizon-0 row. ``pct_converged`` is a settlement-level scalar
            and does not vary by horizon.
        convergence_threshold : float, default 0.5
            **Absolute** divergence threshold (in the panel's divergence units,
            e.g. $/bbl) below which a cohort is considered "converged" at
            settlement: a cohort is "converged" when
            ``|divergence_at_settlement| < convergence_threshold``.

            .. note::
                :mod:`py_signals.analysis.bayesian` uses a parameter of
                the **same name** with a *different meaning*: there it is a
                **relative** (dimensionless) fraction applied multiplicatively
                to the entry-horizon divergence.  Do not assume the two
                thresholds are interchangeable.

        Returns
        -------
        ConvergenceAnalysis
            Analysis results object

        Raises
        ------
        ConfigurationError
            If ``horizons`` is empty.
        InsufficientDataError
            If no complete cohorts available for analysis

        Examples
        --------
        >>> analysis = ConvergenceAnalysis.from_cohorts(
        ...     cohorts=cohort_collection,
        ...     horizons=range(1, 7),
        ...     convergence_threshold=0.5
        ... )
        >>> analysis.n_cohorts
        48
        """
        from py_signals.core.cohort import CohortCollection

        if not isinstance(cohorts, CohortCollection):
            raise TypeError(f"Expected CohortCollection, got {type(cohorts).__name__}")

        # Filter to complete cohorts only
        complete_cohorts = cohorts.filter_complete()
        n_cohorts = complete_cohorts.n_cohorts

        if n_cohorts == 0:
            raise InsufficientDataError(
                "No complete cohorts available for convergence analysis",
                required=1,
                actual=0,
            )

        # Convert horizons range to list
        horizon_list = list(horizons)
        if not horizon_list:
            raise ConfigurationError("At least one horizon must be specified")

        # Sort horizons in descending order for analysis (furthest to nearest)
        sorted_horizons = sorted(horizon_list, reverse=True)

        # Collect divergence data at each horizon across all cohorts, keyed by
        # cohort so consecutive horizons can be paired per cohort.
        horizon_data: dict[int, list[float]] = {h: [] for h in sorted_horizons}
        cohort_divs: dict[int, dict[str, float]] = {h: {} for h in sorted_horizons}
        settlement_divergences: list[float] = []

        for cohort in complete_cohorts:
            # Get divergence at each horizon
            for h in sorted_horizons:
                div = cohort.divergence_at_horizon(h)
                if div is not None:
                    horizon_data[h].append(div)
                    cohort_divs[h][cohort.target_period] = div

            # Get settlement divergence (horizon 0 or closest to settlement)
            settlement_div = cohort.divergence_at_horizon(0)
            if settlement_div is None:
                # If no horizon 0, use horizon 1 as proxy
                settlement_div = cohort.divergence_at_horizon(1)
            if settlement_div is not None:
                settlement_divergences.append(settlement_div)

        # Compute metrics for each horizon
        metrics: dict[int, HorizonMetrics] = {}
        # Nearest further horizon that actually has data. Horizons with no
        # data are skipped, so a gap in the requested list (or in the panel)
        # does not break the pairing.
        prev_h: int | None = None

        for h in sorted_horizons:
            divs = horizon_data[h]

            if len(divs) == 0:
                continue

            # Basic statistics
            mean_div = float(np.mean(divs))
            std_div = float(np.std(divs, ddof=1)) if len(divs) > 1 else 0.0

            # Compression rate: mean change from the previous (further) horizon
            compression_rate: float | None = None
            directional_consistency: float | None = None

            if prev_h is not None:
                changes = []
                converged_count = 0
                prev_cohort_divs = cohort_divs[prev_h]

                # Match cohorts that have both horizons
                for target_period, curr in cohort_divs[h].items():
                    if target_period in prev_cohort_divs:
                        prev = prev_cohort_divs[target_period]

                        # Change in absolute divergence
                        change = abs(prev) - abs(curr)
                        changes.append(change)

                        # Count directional consistency (divergence decreased)
                        if change > 0:
                            converged_count += 1

                if len(changes) > 0:
                    compression_rate = float(np.mean(changes))
                    directional_consistency = converged_count / len(changes)

            # Percentage converged at settlement
            pct_converged = 0.0
            if len(settlement_divergences) > 0:
                converged_at_settlement = sum(
                    1 for d in settlement_divergences if abs(d) < convergence_threshold
                )
                pct_converged = (
                    converged_at_settlement / len(settlement_divergences)
                ) * 100

            # Create metrics
            metrics[h] = HorizonMetrics(
                horizon=h,
                mean_divergence=mean_div,
                std_divergence=std_div,
                compression_rate=compression_rate,
                directional_consistency=directional_consistency,
                pct_converged=pct_converged,
                n_observations=len(divs),
            )

            # Store for next iteration
            prev_h = h

        if not metrics:
            raise InsufficientDataError(
                f"No data available at specified horizons: {horizon_list}",
                required=1,
                actual=0,
            )

        return cls(
            horizons=list(metrics.keys()),
            metrics=metrics,
            n_cohorts=n_cohorts,
        )

    @property
    def horizons(self) -> list[int]:
        """
        Get list of analyzed horizons.

        Returns
        -------
        list[int]
            Sorted list of horizon integers
        """
        return self._horizons

    @property
    def metrics(self) -> dict[int, HorizonMetrics]:
        """
        Get metrics dictionary.

        Returns
        -------
        dict[int, HorizonMetrics]
            Metrics keyed by horizon
        """
        return self._metrics.copy()

    @property
    def n_cohorts(self) -> int:
        """
        Get number of cohorts analyzed.

        Returns
        -------
        int
            Number of complete cohorts in analysis
        """
        return self._n_cohorts

    @property
    def pct_converged(self) -> float:
        """
        Settlement-level convergence rate for the analysed cohort population.

        This is the same scalar attached to every :class:`HorizonMetrics` row
        (``pct_converged`` does not vary by horizon). Prefer this property when
        you need the single settlement rate rather than the repeated per-row
        value.

        Returns
        -------
        float
            Percentage in ``[0, 100]``. Returns ``nan`` when no horizon metrics
            are available.
        """
        if not self._metrics:
            return float("nan")
        # All horizons share the same settlement-level rate
        any_horizon = next(iter(self._metrics.values()))
        return float(any_horizon.pct_converged)

    @property
    def mean_path(self) -> pd.Series:
        """
        Get average divergence by horizon across all cohorts.

        Returns
        -------
        pd.Series
            Series indexed by horizon with mean divergence values
        """
        return pd.Series(
            {h: m.mean_divergence for h, m in self._metrics.items()},
            name="mean_divergence",
        ).sort_index()

    @property
    def std_path(self) -> pd.Series:
        """
        Get standard deviation of divergence by horizon.

        Returns
        -------
        pd.Series
            Series indexed by horizon with std divergence values
        """
        return pd.Series(
            {h: m.std_divergence for h, m in self._metrics.items()},
            name="std_divergence",
        ).sort_index()

    @property
    def compression_rate(self) -> float:
        """
        Get mean compression rate across all horizons.

        Returns
        -------
        float
            Average compression rate (positive = convergence). Returns ``nan``
            when no horizon has a compression rate (e.g. only one horizon with
            data), so "no data" is not reported as a real ``0.0``.
        """
        rates = [
            m.compression_rate
            for m in self._metrics.values()
            if m.compression_rate is not None
        ]
        return float(np.mean(rates)) if rates else float("nan")

    @property
    def directional_consistency(self) -> float:
        """
        Get mean directional consistency across all horizons.

        Returns
        -------
        float
            Average directional consistency (0 to 1). Returns ``nan`` when no
            horizon has a value (e.g. only one horizon with data).
        """
        consistencies = [
            m.directional_consistency
            for m in self._metrics.values()
            if m.directional_consistency is not None
        ]
        return float(np.mean(consistencies)) if consistencies else float("nan")

    @property
    def terminal_accuracy(self) -> float:
        """
        Get mean absolute divergence at the nearest horizon.

        Represents how close cohorts get to zero at settlement.

        Returns
        -------
        float
            Mean absolute divergence at M+1 (closest to settlement)
        """
        min_horizon = min(self._horizons) if self._horizons else 1
        if min_horizon in self._metrics:
            return abs(self._metrics[min_horizon].mean_divergence)
        return 0.0

    @property
    def pct_crossed_zero(self) -> float:
        """
        Get percentage of cohorts that crossed zero during convergence.

        Note: This is estimated from directional consistency and
        mean divergence patterns.

        Returns
        -------
        float
            Estimated percentage that crossed zero (0 to 100)
        """
        # Estimate based on mean divergence sign changes across horizons
        if len(self._horizons) < 2:
            return 0.0

        sorted_horizons = sorted(self._horizons, reverse=True)
        mean_divs = [self._metrics[h].mean_divergence for h in sorted_horizons]

        # Count sign changes
        sign_changes = 0
        for i in range(1, len(mean_divs)):
            if (mean_divs[i] > 0) != (mean_divs[i - 1] > 0):
                sign_changes += 1

        # If mean path crosses zero, estimate cohort crossing rate
        # Use directional consistency as proxy
        if sign_changes > 0:
            return self.directional_consistency * 100
        return 0.0

    @property
    def horizon_breakdown(self) -> dict[int, HorizonMetrics]:
        """
        Get detailed metrics breakdown by horizon.

        Alias for metrics property, provided for API consistency with spec.

        Returns
        -------
        dict[int, HorizonMetrics]
            Metrics keyed by horizon
        """
        return self.metrics

    def get_horizon(self, h: int) -> HorizonMetrics:
        """
        Get metrics for a specific horizon.

        Parameters
        ----------
        h : int
            Horizon to retrieve (e.g., 1 for M+1, 2 for M+2)

        Returns
        -------
        HorizonMetrics
            Metrics for the specified horizon

        Raises
        ------
        KeyError
            If horizon not found in analysis

        Examples
        --------
        >>> metrics = analysis.get_horizon(2)
        >>> print(f"Mean divergence at M+2: ${metrics.mean_divergence:.2f}")
        Mean divergence at M+2: $0.28
        """
        if h not in self._metrics:
            available = [horizon_to_label(x) for x in self._horizons]
            raise KeyError(
                f"Horizon {horizon_to_label(h)} not found in analysis. "
                f"Available horizons: {', '.join(available)}"
            )
        return self._metrics[h]

    def compare_horizons(self) -> pd.DataFrame:
        """
        Compare convergence metrics across all horizons.

        Returns a DataFrame with one row per horizon and columns:
        horizon, compression_rate, directional_consistency, n_cohorts,
        mean_divergence, std_divergence.

        This eliminates the manual loop pattern users typically write
        when comparing metrics across horizons in notebooks.

        Returns
        -------
        pd.DataFrame
            Horizon-level comparison table sorted by horizon descending
            (M+6 first, M+1 last). Columns:

            - horizon : int — the relative horizon
            - compression_rate : float or NaN — mean compression from prior horizon
            - directional_consistency : float or NaN — fraction showing convergence
            - n_cohorts : int — number of cohort observations at this horizon
            - mean_divergence : float — mean divergence at this horizon
            - std_divergence : float — standard deviation of divergence

        Examples
        --------
        >>> comparison = analysis.compare_horizons()
        >>> comparison
           horizon  compression_rate  directional_consistency  n_cohorts  mean_divergence  std_divergence
        0        6               NaN                      NaN         15           0.8012          0.0198
        1        5            0.1500                     0.93         15           0.6502          0.0187
        ...
        """
        rows = []
        for h in sorted(self._horizons, reverse=True):
            m = self._metrics[h]
            rows.append(
                {
                    "horizon": m.horizon,
                    "compression_rate": m.compression_rate,
                    "directional_consistency": m.directional_consistency,
                    "n_cohorts": m.n_observations,
                    "mean_divergence": m.mean_divergence,
                    "std_divergence": m.std_divergence,
                }
            )
        return pd.DataFrame(rows).reset_index(drop=True)

    def summary(self) -> str:
        """
        Generate human-readable summary of convergence analysis.

        Returns
        -------
        str
            Multi-line formatted summary table

        Examples
        --------
        >>> print(analysis.summary())
        Convergence Analysis: n=48 completed cohorts
        ============================================
        Settlement pct_converged: 85%  (same rate on every horizon row)
        <BLANKLINE>
        Horizon | Mean Div | Compression | Direction   | Pct Converged
                | ($/bbl)  | Rate ($/mo) | Consistency | by Settlement
        --------+----------+-------------+-------------+--------------
        M+6     | +0.82    | --          | --          | 85%
        ...
        """
        lines = [
            f"Convergence Analysis: n={self.n_cohorts} completed cohorts",
            "=" * 60,
            "",
        ]
        if self._metrics:
            lines.append(
                f"Settlement pct_converged: {self.pct_converged:.0f}%  "
                "(same rate on every horizon row)"
            )
            lines.append("")

        # Table header
        lines.append("Horizon | Mean Div | Compression | Direction   | Pct Converged")
        lines.append("        | ($/bbl)  | Rate ($/mo) | Consistency | by Settlement")
        lines.append("--------+----------+-------------+-------------+--------------")

        # Sort horizons in descending order for display (furthest to nearest)
        sorted_horizons = sorted(self._horizons, reverse=True)

        for h in sorted_horizons:
            metrics = self._metrics[h]
            label = horizon_to_label(h)

            # Format values
            mean_div = f"{metrics.mean_divergence:+.2f}"

            if metrics.compression_rate is not None:
                comp_rate = f"{metrics.compression_rate:.2f}"
            else:
                comp_rate = "--"

            if metrics.directional_consistency is not None:
                direction = f"{metrics.directional_consistency * 100:.0f}%"
            else:
                direction = "--"

            pct_conv = f"{metrics.pct_converged:.0f}%"

            # Format row
            line = (
                f"{label:7} | {mean_div:8} | {comp_rate:11} | "
                f"{direction:11} | {pct_conv:12}"
            )
            lines.append(line)

        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert analysis results to pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per horizon, columns for all metrics

        Examples
        --------
        >>> df = analysis.to_dataframe()
        >>> df.columns.tolist()
        ['horizon', 'mean_divergence', 'std_divergence', 'compression_rate',
         'directional_consistency', 'pct_converged', 'n_observations']
        >>> df['horizon'].tolist()
        [1, 2, 3, 4, 5, 6]
        """
        rows = []
        for h in sorted(self._horizons):
            metrics = self._metrics[h]
            rows.append(
                {
                    "horizon": metrics.horizon,
                    "mean_divergence": metrics.mean_divergence,
                    "std_divergence": metrics.std_divergence,
                    "compression_rate": metrics.compression_rate,
                    "directional_consistency": metrics.directional_consistency,
                    "pct_converged": metrics.pct_converged,
                    "n_observations": metrics.n_observations,
                }
            )
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        """Return string representation."""
        n_horizons = len(self._horizons)
        horizon_range = (
            f"{horizon_to_label(max(self._horizons))} to "
            f"{horizon_to_label(min(self._horizons))}"
        )
        return (
            f"ConvergenceAnalysis(n_cohorts={self.n_cohorts}, "
            f"horizons={n_horizons} ({horizon_range}))"
        )


def analyze_convergence(
    cohorts: CohortCollection,
    horizons: range = range(1, 7),
    convergence_threshold: float = 0.5,
    *,
    absolute_threshold: float | None = None,
) -> ConvergenceAnalysis:
    """
    Analyze convergence patterns across cohorts.

    Convenience function that wraps ConvergenceAnalysis.from_cohorts().
    Aggregates divergence behavior across multiple cohorts to understand
    typical convergence dynamics at different horizons from settlement.

    Parameters
    ----------
    cohorts : CohortCollection
        Collection of cohorts to analyze
    horizons : range, default range(1, 7)
        Horizons to analyze (default: M+1 through M+6)
        Each horizon's ``compression_rate`` and
        ``directional_consistency`` compare it with the nearest further
        requested horizon that has data, so the furthest horizon has
        none. Settlement is horizon 0 and is excluded by the default; to
        measure entry horizon ``h`` to settlement pass ``[h, 0]`` and read
        the horizon-0 row. ``pct_converged`` is a settlement-level scalar
        and does not vary by horizon.
    convergence_threshold : float, default 0.5
        **Absolute** divergence threshold (in the panel's divergence units,
        e.g. $/bbl) below which a cohort is considered "converged" at
        settlement: ``|divergence_at_settlement| < convergence_threshold``.
        Prefer ``absolute_threshold=`` for clarity.
    absolute_threshold : float, optional
        Preferred alias for ``convergence_threshold``. When provided, overrides
        ``convergence_threshold``.

        .. note::
            :mod:`py_signals.analysis.bayesian` uses ``relative_threshold`` /
            ``convergence_threshold`` with a *different meaning* (relative
            fraction). Do not assume the two thresholds are interchangeable.

    Returns
    -------
    ConvergenceAnalysis
        Analysis results object with metrics for each horizon

    Raises
    ------
    ConfigurationError
        If ``horizons`` is empty.
    InsufficientDataError
        If no complete cohorts available for analysis

    Examples
    --------
    >>> from py_signals.analysis.convergence import analyze_convergence
    >>> analysis = analyze_convergence(
    ...     cohorts=cohort_collection,
    ...     horizons=range(1, 7),
    ...     absolute_threshold=0.5,
    ... )
    >>> print(analysis.summary())
    Convergence Analysis: n=48 completed cohorts
    ...
    >>> df = analysis.to_dataframe()
    >>> df.head()
       horizon  mean_divergence  std_divergence  ...
    0        1             0.12            0.08  ...
    """
    if absolute_threshold is not None:
        convergence_threshold = absolute_threshold
    return ConvergenceAnalysis.from_cohorts(
        cohorts=cohorts,
        horizons=horizons,
        convergence_threshold=convergence_threshold,
    )


def convergence_by_quantile(
    panel: DivergencePanel,
    n_quantiles: int = 4,
    horizons: list[int] | None = None,
    convergence_threshold: float = 0.5,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Analyze convergence behavior segmented by divergence magnitude quantile.

    Buckets observations by initial divergence magnitude (at the entry horizon)
    into n_quantiles groups. A target observed on several dates at the entry
    horizon (weekly or daily panels) enters once, at its earliest observation,
    so ``n_cohorts`` sums to at most the number of target periods. then computes convergence metrics for each group.
    High-divergence quantiles may show different convergence dynamics than
    low-divergence quantiles — analogous to quantile analysis in factor research.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data and computed divergence column
    n_quantiles : int, default 4
        Number of quantile buckets (4 = quartiles, 5 = quintiles)
    horizons : list[int], optional
        Entry horizons to analyze (default: [2, 3, 4])
    convergence_threshold : float, default 0.5
        Absolute divergence threshold below which convergence is considered complete
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - quantile: int (1 = lowest divergence, n_quantiles = highest)
        - horizon: int
        - quantile_label: str (e.g., "Q1 (Low)", "Q4 (High)")
        - mean_entry_divergence: float (mean |divergence| at entry horizon)
        - mean_convergence: float (mean reduction in |divergence| to settlement)
        - convergence_rate: float (fraction converging below threshold)
        - n_cohorts: int
        - mean_compression_rate: float (compression from entry to settlement)

    Raises
    ------
    InsufficientDataError
        If panel has fewer than n_quantiles * 2 observations

    Examples
    --------
    >>> result = convergence_by_quantile(panel, n_quantiles=4)
    >>> result
       quantile  horizon quantile_label  mean_entry_divergence  ...
    0         1        2   Q1 (Low)                      0.12  ...
    1         2        2   Q2                            0.28  ...
    """
    panel = _apply_as_of(panel, as_of)
    if horizons is None:
        horizons = [2, 3, 4]

    df = panel.to_dataframe().sort_values("observation_date", kind="stable")
    _refuse_stacked_groups(
        df, action="filter to one series before convergence_by_quantile()."
    )

    total_obs = df["divergence"].notna().sum()
    if total_obs < n_quantiles * 2:
        raise InsufficientDataError(
            f"Panel has {total_obs} non-null observations, "
            f"need at least {n_quantiles * 2} for {n_quantiles} quantiles",
            required=n_quantiles * 2,
            actual=int(total_obs),
        )

    def _make_label(q: int) -> str:
        if q == 1:
            return "Q1 (Low)"
        if q == n_quantiles:
            return f"Q{n_quantiles} (High)"
        return f"Q{q}"

    rows: list[dict[str, Any]] = []

    for h in horizons:
        entry_df = df[(df["relative_horizon"] == h) & df["divergence"].notna()].copy()
        # Sub-monthly panels observe a target many times at the same horizon:
        # keep its earliest observation so each target lands in one quantile.
        entry_df = entry_df.drop_duplicates("target_period", keep="first")
        if entry_df.empty:
            continue

        entry_df["abs_div"] = entry_df["divergence"].abs()

        # Assign quantile labels (1 = lowest magnitude)
        try:
            entry_df["quantile"] = (
                pd.qcut(
                    entry_df["abs_div"], n_quantiles, labels=False, duplicates="drop"
                )
                + 1
            ).astype(int)
        except ValueError:
            # If not enough distinct values, skip this horizon
            continue

        for q in range(1, n_quantiles + 1):
            q_rows = entry_df[entry_df["quantile"] == q]
            if q_rows.empty:
                continue

            cohort_ids = q_rows["target_period"].unique()
            n_cohorts = len(cohort_ids)
            mean_entry = float(q_rows["abs_div"].mean())

            # For each cohort, compute convergence from entry horizon to settlement proxy
            convergences: list[float] = []
            compression_rates: list[float] = []
            converged_count = 0

            for target in cohort_ids:
                entry_abs = float(
                    q_rows.loc[q_rows["target_period"] == target, "abs_div"].iloc[0]
                )
                # Settlement proxy: lowest horizon available for this cohort
                cohort_all = df[df["target_period"] == target]
                settled = cohort_all[cohort_all["divergence"].notna()]
                if settled.empty:
                    continue
                min_h = int(settled["relative_horizon"].min())
                settlement_row = settled[settled["relative_horizon"] == min_h]
                # Latest observation at the lowest horizon (closest to settlement).
                settlement_abs = float(settlement_row["divergence"].abs().iloc[-1])

                convergence = entry_abs - settlement_abs
                convergences.append(convergence)

                if entry_abs > 0:
                    compression_rates.append(convergence / entry_abs)

                if settlement_abs < convergence_threshold:
                    converged_count += 1

            mean_convergence = (
                float(np.mean(convergences)) if convergences else float("nan")
            )
            convergence_rate = (
                converged_count / n_cohorts if n_cohorts > 0 else float("nan")
            )
            mean_compression = (
                float(np.mean(compression_rates)) if compression_rates else float("nan")
            )

            rows.append(
                {
                    "quantile": q,
                    "horizon": h,
                    "quantile_label": _make_label(q),
                    "mean_entry_divergence": mean_entry,
                    "mean_convergence": mean_convergence,
                    "convergence_rate": convergence_rate,
                    "n_cohorts": n_cohorts,
                    "mean_compression_rate": mean_compression,
                }
            )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["horizon", "quantile"]).reset_index(drop=True)

    return result


def detect_regime_breaks(
    panel: DivergencePanel,
    *,
    window: int = 24,
    threshold: float = 4.0,
    metric: str = "compression_rate",
    cusum_k: float = 0.5,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Detect structural breaks in signal convergence behavior via CUSUM.

    Uses a two-sided CUSUM (Cumulative Sum control chart) to identify
    persistent shifts in the chosen metric.  The first ``window`` observations
    serve as a burn-in period to estimate the in-control mean and standard
    deviation; CUSUM statistics are then accumulated for subsequent dates.

    Unlike the z-score approach, CUSUM accumulates small, persistent deviations
    and is therefore more sensitive to gradual regime changes while being
    robust against isolated spikes.

    Parameters
    ----------
    panel : DivergencePanel
        The divergence panel to analyze.
    window : int, default 24
        Number of observations used as the burn-in period to estimate the
        in-control mean and standard deviation (μ₀, σ₀).
    threshold : float, default 4.0
        CUSUM decision interval *h* in units of σ₀.  A break is signalled
        when ``cusum_pos > threshold`` or ``cusum_neg > threshold``.
        Standard practice recommends h ≈ 4–5 for a 0.5 % false-alarm rate.
    metric : str, default "compression_rate"
        Metric to monitor:

        - ``'compression_rate'``: expanding mean, over cohorts, of each cohort's
          divergence-on-horizon slope using only observations up to that date.
        - ``'mean_divergence'``: mean absolute divergence on each observation date.
        - ``'ic'``: Spearman rank-correlation (information coefficient) of
          |divergence| at M+2 to M+4 with its reduction by M+1, expanding over
          all cohorts observed up to each date.
    cusum_k : float, default 0.5
        Allowable slack *k* in units of σ₀ (half the minimum shift size to
        detect).  Typical value: 0.5 (detects shifts ≥ 1σ).
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:

        - ``observation_date`` : datetime
        - ``metric_value`` : float — value of the chosen metric
        - ``rolling_mean`` : float — burn-in mean (μ₀), constant after burn-in
        - ``rolling_std`` : float — burn-in std (σ₀), constant after burn-in
        - ``z_score`` : float — (metric_value − μ₀) / σ₀ for reference
        - ``cusum_pos`` : float — upper CUSUM statistic (detects upward shifts)
        - ``cusum_neg`` : float — lower CUSUM statistic (detects downward shifts)
        - ``is_break`` : bool — ``cusum_pos > threshold`` or ``cusum_neg > threshold``

    Raises
    ------
    ConfigurationError
        If *metric* is not one of the valid choices or *cusum_k* is not
        positive.  ``ConfigurationError`` also subclasses ``ValueError``
        so existing ``pytest.raises(ValueError)`` callers are unaffected.
    InsufficientDataError
        If the panel contains fewer unique observation dates than
        ``window + 1``.

    Examples
    --------
    >>> breaks = detect_regime_breaks(panel, window=24, threshold=4.0)
    >>> breaks[breaks["is_break"]]
       observation_date  metric_value  rolling_mean  rolling_std  z_score  \\
    25       2024-04-15        -0.02          0.05         0.03    -2.33   \\
       cusum_pos  cusum_neg  is_break
    25       0.00       4.17      True
    """
    panel = _apply_as_of(panel, as_of)
    valid_metrics = {"compression_rate", "mean_divergence", "ic"}
    if metric not in valid_metrics:
        raise ConfigurationError(
            f"metric must be one of {sorted(valid_metrics)!r}, got {metric!r}"
        )
    if cusum_k <= 0:
        raise ConfigurationError(f"cusum_k must be positive, got {cusum_k}")

    df = panel.to_dataframe()
    _refuse_stacked_groups(
        df, action="filter to one series before detect_regime_breaks()."
    )
    if df.empty:
        raise InsufficientDataError(
            "Panel is empty — cannot detect regime breaks",
            required=window + 1,
            actual=0,
        )

    # Build a time series of the chosen metric keyed by observation_date
    metric_series = _build_regime_metric_series(panel, df, metric)

    if len(metric_series) < window + 1:
        raise InsufficientDataError(
            f"Need at least {window + 1} observation dates for a window of "
            f"{window}, got {len(metric_series)}",
            required=window + 1,
            actual=len(metric_series),
        )

    # --- Burn-in: estimate μ₀ and σ₀ from the first `window` observations ---
    burn_in_vals = metric_series.iloc[:window].values
    mu0 = float(np.mean(burn_in_vals))
    sigma0 = float(np.std(burn_in_vals, ddof=1))
    # Guard against zero std (constant signal)
    if sigma0 < 1e-12:
        sigma0 = 1e-12

    # --- CUSUM accumulation ---
    # Standardised CUSUM:
    #   S_pos_t = max(0, S_pos_{t-1} + z_t - k)   upward shift
    #   S_neg_t = max(0, S_neg_{t-1} - z_t - k)   downward shift
    rows: list[dict] = []
    s_pos = 0.0
    s_neg = 0.0

    for i, obs_date in enumerate(metric_series.index):
        mv = float(metric_series.iloc[i])
        z = (mv - mu0) / sigma0

        if i < window:
            # Burn-in period: CUSUM not yet started; record NaN for CUSUM cols
            rows.append(
                {
                    "observation_date": obs_date,
                    "metric_value": mv,
                    "rolling_mean": np.nan,
                    "rolling_std": np.nan,
                    "z_score": np.nan,
                    "cusum_pos": np.nan,
                    "cusum_neg": np.nan,
                    "is_break": False,
                }
            )
        else:
            # Update CUSUM
            s_pos = max(0.0, s_pos + z - cusum_k)
            s_neg = max(0.0, s_neg - z - cusum_k)
            is_break = (s_pos > threshold) or (s_neg > threshold)
            rows.append(
                {
                    "observation_date": obs_date,
                    "metric_value": mv,
                    "rolling_mean": mu0,
                    "rolling_std": sigma0,
                    "z_score": z,
                    "cusum_pos": s_pos,
                    "cusum_neg": s_neg,
                    "is_break": is_break,
                }
            )

    result = pd.DataFrame(rows)
    result["observation_date"] = pd.to_datetime(result["observation_date"])
    return result


def _build_regime_metric_series(
    panel: DivergencePanel,
    df: pd.DataFrame,
    metric: str,
) -> pd.Series:
    """
    Build a time-indexed Series of the chosen regime-detection metric.

    Parameters
    ----------
    panel : DivergencePanel
        Original panel (used for cohort-based metrics).
    df : pd.DataFrame
        Panel data as a DataFrame.
    metric : str
        One of 'compression_rate', 'mean_divergence', 'ic'.

    Returns
    -------
    pd.Series
        Float Series indexed by sorted observation_date.
    """
    if metric == "mean_divergence":
        # Mean of |divergence| per observation date
        series = (
            df.groupby("observation_date")["divergence"]
            .apply(lambda x: x.abs().mean())
            .sort_index()
        )
        series.name = "mean_divergence"
        return series

    if metric == "compression_rate":
        # For each observation date, compute the mean compression rate of
        # all cohorts that have at least 2 horizons up to that date.
        cohorts = panel.as_cohorts()
        dates = sorted(df["observation_date"].unique())
        values: dict = {}
        for d in dates:
            rates: list[float] = []
            for cohort in cohorts:
                cpath = cohort.convergence_path
                eligible = cpath[cpath["observation_date"] <= d]
                if len(eligible) < 2:
                    continue
                horizons = eligible["relative_horizon"].values
                divergences = eligible["divergence"].values
                if len(np.unique(horizons)) < 2:
                    continue
                # Simple linear regression slope
                mean_h = np.mean(horizons)
                mean_d = np.mean(divergences)
                denom = np.sum((horizons - mean_h) ** 2)
                if denom == 0:
                    continue
                slope = float(
                    np.sum((horizons - mean_h) * (divergences - mean_d)) / denom
                )
                rates.append(slope)
            values[d] = float(np.mean(rates)) if rates else np.nan
        series = pd.Series(values, name="compression_rate")
        series.index = pd.to_datetime(series.index)
        series = series.sort_index().dropna()
        return series

    # metric == "ic"
    from scipy import stats as sp_stats

    cohorts = panel.as_cohorts()
    # Pre-compute (entry_div, convergence, obs_date) triples
    records: list[dict] = []
    for cohort in cohorts:
        for h in [2, 3, 4]:
            entry_div = cohort.divergence_at_horizon(h)
            if entry_div is None:
                continue
            exit_div = cohort.divergence_at_horizon(1)
            if exit_div is None:
                continue
            cpath = cohort.convergence_path
            mask = cpath["relative_horizon"] == h
            if not mask.any():
                continue
            obs_date = pd.to_datetime(cpath.loc[mask, "observation_date"].iloc[0])
            records.append(
                {
                    "observation_date": obs_date,
                    "entry_div": abs(float(entry_div)),
                    "convergence": abs(float(entry_div)) - abs(float(exit_div)),
                }
            )

    if not records:
        return pd.Series(dtype=float, name="ic")

    pairs_df = pd.DataFrame(records).sort_values("observation_date")
    dates = sorted(pairs_df["observation_date"].unique())
    values_ic: dict = {}
    for d in dates:
        subset = pairs_df[pairs_df["observation_date"] <= d]
        if len(subset) < 6:
            continue
        corr, _ = sp_stats.spearmanr(
            subset["entry_div"].values, subset["convergence"].values
        )
        if not np.isnan(corr):
            values_ic[d] = float(corr)

    series = pd.Series(values_ic, name="ic")
    series.index = pd.to_datetime(series.index)
    series = series.sort_index()
    return series


def detect_convergence_failures(
    panel: DivergencePanel,
    threshold: float = 0.0,
    min_horizons: int = 2,
    *,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Identify cohorts where divergence worsened instead of converging.

    A convergence failure occurs when the absolute divergence at a later horizon
    is larger than at an earlier horizon — the gap between fundamentals and the
    market grew instead of shrinking as settlement approached.

    Parameters
    ----------
    panel : DivergencePanel
        Panel containing divergence observations across multiple cohorts.
    threshold : float, optional
        Minimum worsening (in divergence units) to flag as a failure.
        Default 0.0 flags any worsening, however small.
    min_horizons : int, optional
        Minimum number of horizons a cohort must have to be evaluated.
        Default 2.
    as_of : str or pandas.Timestamp, optional
        Point-in-time cutoff. When given, the panel is first filtered with
        ``panel.as_of(as_of)`` (rows with ``observation_date <= as_of``), so
        ``f(panel, as_of=d)`` equals ``f(panel.as_of(d))``. ``None`` (default)
        uses the panel as passed.

    Returns
    -------
    pd.DataFrame
        One row per cohort with columns:
        - target_period: the settlement month
        - initial_divergence: divergence at furthest horizon
        - final_divergence: divergence at nearest horizon
        - abs_change: final_abs - initial_abs (positive = worsened)
        - failed: bool — True if divergence worsened by more than threshold
        - failure_magnitude: how much worse (positive = worse)
        - n_horizons: number of horizons observed

    Raises
    ------
    ConfigurationError
        If the panel stacks more than one ``group`` series.
    InsufficientDataError
        If no cohorts have enough horizons to evaluate.

    Examples
    --------
    >>> failures = detect_convergence_failures(panel)
    >>> print(failures[failures["failed"]].shape[0], "cohorts failed to converge")
    """
    panel = _apply_as_of(panel, as_of)
    df = panel.to_dataframe()
    _refuse_stacked_groups(
        df,
        action="filter to one series before detect_convergence_failures().",
    )
    records = []

    for target, group in df.groupby("target_period"):
        group_sorted = group.sort_values("relative_horizon", ascending=False)
        if len(group_sorted) < min_horizons:
            continue

        initial_abs = abs(group_sorted["divergence"].iloc[0])
        final_abs = abs(group_sorted["divergence"].iloc[-1])
        change = final_abs - initial_abs  # positive = worsened
        failed = change > threshold

        records.append(
            {
                "target_period": target,
                "initial_divergence": group_sorted["divergence"].iloc[0],
                "final_divergence": group_sorted["divergence"].iloc[-1],
                "abs_change": change,
                "failed": failed,
                "failure_magnitude": max(0.0, change),
                "n_horizons": len(group_sorted),
            }
        )

    if not records:
        raise InsufficientDataError(
            f"No cohorts had at least {min_horizons} horizons. "
            "Cannot detect convergence failures."
        )

    result = pd.DataFrame(records)
    result["target_period"] = result["target_period"].astype(str)
    return result.sort_values("target_period").reset_index(drop=True)
