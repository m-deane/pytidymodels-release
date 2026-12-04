"""
Cohort analysis classes for tracking settlement month convergence patterns.

A Cohort tracks the SAME settlement month through time, showing how divergence
for that specific settlement month evolved from early horizons through to settlement.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from py_signals.analysis.convergence import ConvergenceAnalysis
    from py_signals.core.divergence_panel import DivergencePanel

from py_signals.exceptions import InsufficientDataError
from py_signals.utils.horizon import horizon_to_label
from py_signals.utils.validation import _refuse_stacked_groups


class Cohort:
    """
    Single settlement month tracked through time.

    Tracks how divergence for a specific settlement month (target_period) evolves
    from early observation horizons through to settlement.

    Parameters
    ----------
    target_period : str
        The settlement/delivery period being tracked (e.g., "2025-03" or "Mar-25")
    data : pd.DataFrame
        DataFrame with columns:
        - observation_date: Date when observation was made
        - relative_horizon: Months to settlement (1=M+1, 2=M+2, etc.)
        - divergence: Divergence value at this observation
        - fundamental_value: Fundamental value at observation
        - forward_value: Forward price at observation
        - settlement_value: Final settlement value (if cohort is complete)

    Attributes
    ----------
    target_period : str
        The settlement period being tracked
    convergence_path : pd.DataFrame
        Time series showing divergence evolution with columns:
        observation_date, relative_horizon, divergence
    is_complete : bool
        True if the cohort has a point-in-time settlement print
        (M+0 / post-settlement ``settlement_value``, not merely a row in
        the settlements table)
    n_observations : int
        Number of observations in the cohort

    Examples
    --------
    >>> cohort = Cohort("2025-03", cohort_data)
    >>> cohort.target_period
    '2025-03'
    >>> cohort.is_complete
    True
    >>> cohort.compression_rate()
    0.042
    >>> cohort.divergence_at_horizon(2)
    0.156
    """

    def __init__(self, target_period: str, data: pd.DataFrame) -> None:
        """
        Initialize a Cohort.

        Parameters
        ----------
        target_period : str
            The settlement/delivery period being tracked
        data : pd.DataFrame
            Cohort data with required columns
        """
        self._target_period = target_period
        self._data = data.copy()

        # Validate required columns
        required_cols = {
            "observation_date",
            "relative_horizon",
            "divergence",
            "fundamental_value",
            "forward_value",
        }
        missing_cols = required_cols - set(self._data.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Sort by observation date for consistent ordering
        self._data = self._data.sort_values("observation_date").reset_index(drop=True)

    @property
    def target_period(self) -> str:
        """
        Get the target settlement period.

        Returns
        -------
        str
            Settlement period identifier
        """
        return self._target_period

    @property
    def convergence_path(self) -> pd.DataFrame:
        """
        Get the convergence path time series.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: observation_date, relative_horizon, divergence
        """
        return self._data[["observation_date", "relative_horizon", "divergence"]].copy()

    @property
    def is_complete(self) -> bool:
        """
        Check if cohort has reached settlement.

        After ``align()``'s settlement as-of gate, ``settlement_value`` is
        populated only on M+0 / post-settlement rows (``relative_horizon <= 0``).
        A settlements table that already lists this period is not enough;
        the cohort must include a delivery-month observation.

        Returns
        -------
        bool
            True if ``settlement_value`` is non-null on at least one M+0 or
            post-settlement row (``relative_horizon <= 0``).
        """
        if "settlement_value" not in self._data.columns:
            return False
        at_or_after = self._data["relative_horizon"] <= 0
        return bool((self._data["settlement_value"].notna() & at_or_after).any())

    @property
    def n_observations(self) -> int:
        """
        Get the number of observations.

        Returns
        -------
        int
            Count of observations in the cohort
        """
        return len(self._data)

    @property
    def horizons(self) -> list[int]:
        """
        Get sorted list of relative horizons present in this cohort.

        Returns
        -------
        list[int]
            Sorted list of horizon integers (e.g., [1, 2, 3, 4, 5, 6])
        """
        return sorted(self._data["relative_horizon"].unique().astype(int).tolist())

    @property
    def observations(self) -> pd.DataFrame:
        """
        Get full observation DataFrame.

        Returns
        -------
        pd.DataFrame
            Copy of internal cohort data
        """
        return self._data.copy()

    @property
    def realized_settlement(self) -> float | None:
        """
        Get realized settlement value if cohort is complete.

        Returns
        -------
        float or None
            Settlement value if available, None otherwise
        """
        if "settlement_value" not in self._data.columns:
            return None
        settlement_vals = self._data["settlement_value"].dropna()
        if len(settlement_vals) == 0:
            return None
        return float(settlement_vals.iloc[0])

    def at_horizon(self, h: int | list[int] | range) -> Cohort:
        """
        Filter cohort to specific horizon(s).

        Parameters
        ----------
        h : int, list[int], or range
            Horizon(s) to filter to. A ``range`` is treated as the set of
            horizons it enumerates (matching ``DivergencePanel.at_horizon``).

        Returns
        -------
        Cohort
            New Cohort instance with filtered data

        Examples
        --------
        >>> m2_only = cohort.at_horizon(2)
        >>> m2_m3 = cohort.at_horizon([2, 3])
        >>> m1_to_m6 = cohort.at_horizon(range(1, 7))
        """
        if isinstance(h, int):
            h = [h]
        filtered = self._data[self._data["relative_horizon"].isin(h)].copy()
        return Cohort(self._target_period, filtered)

    def before_settlement(self, days: int | None = None) -> Cohort:
        """
        Filter observations to those before settlement.

        Parameters
        ----------
        days : int, optional
            If provided, filter to observations at least `days` before
            the last observation date. If None, returns all observations
            except the final one.

        Returns
        -------
        Cohort
            New Cohort instance with filtered data
        """
        if len(self._data) <= 1:
            return Cohort(self._target_period, self._data.copy())

        if days is not None:
            last_date = self._data["observation_date"].max()
            cutoff = last_date - pd.Timedelta(days=days)
            filtered = self._data[self._data["observation_date"] <= cutoff].copy()
        else:
            # Exclude final observation
            filtered = self._data.iloc[:-1].copy()

        return Cohort(self._target_period, filtered)

    def compression_rate(self) -> float:
        """
        Calculate average divergence compression per period.

        Measures how much divergence changes per horizon step. A positive rate
        indicates convergence toward fundamentals (divergence higher at distant
        horizons, decreasing as settlement approaches).

        Returns
        -------
        float
            Average change in divergence per horizon step. Positive values
            indicate convergence (divergence higher at higher horizons), negative
            values indicate divergence (divergence increasing as settlement nears).

        Raises
        ------
        InsufficientDataError
            If fewer than 2 observations available

        Notes
        -----
        Computed as the slope of divergence vs. relative_horizon. Since higher
        horizons are farther from settlement, a positive slope means divergence
        decreases as we approach settlement (convergence).
        """
        if self.n_observations < 2:
            raise InsufficientDataError(
                "Need at least 2 observations to compute compression rate",
                required=2,
                actual=self.n_observations,
            )

        # Compute slope: change in divergence MAGNITUDE per unit horizon.
        # Convergence is the |divergence| shrinking toward settlement (lower horizon),
        # so we regress abs(divergence) — using signed divergence would invert the
        # slope sign for negative-divergence cohorts and misread convergence as
        # divergence. Positive slope = |divergence| larger at higher horizon = converges.
        horizons = self._data["relative_horizon"].values
        divergences = np.abs(self._data["divergence"].values)

        # Use linear regression: divergence = a + b * horizon
        # compression_rate = b (positive slope means convergence)
        if len(np.unique(horizons)) < 2:
            raise InsufficientDataError(
                "Need observations at multiple horizons to compute compression rate",
                required=2,
                actual=len(np.unique(horizons)),
            )

        # Simple linear regression
        mean_h = np.mean(horizons)
        mean_d = np.mean(divergences)
        slope = np.sum((horizons - mean_h) * (divergences - mean_d)) / np.sum(
            (horizons - mean_h) ** 2
        )

        # Return slope: positive = convergence (divergence higher at higher horizons)
        return slope

    def divergence_at_horizon(self, h: int) -> float | None:
        """
        Get divergence at a specific horizon.

        Parameters
        ----------
        h : int
            Relative horizon (e.g., 1 for M+1, 2 for M+2)

        Returns
        -------
        float or None
            Divergence value at the horizon, or None if not available

        Examples
        --------
        >>> cohort.divergence_at_horizon(2)
        0.156
        >>> cohort.divergence_at_horizon(10)
        None
        """
        mask = self._data["relative_horizon"] == h
        if not mask.any():
            return None

        # If multiple observations at same horizon, return most recent
        matched = self._data.loc[mask]
        return matched.iloc[-1]["divergence"]

    def summary(self) -> str:
        """
        Generate a human-readable summary of the cohort.

        Returns
        -------
        str
            Multi-line summary string

        Examples
        --------
        >>> print(cohort.summary())
        Cohort: Mar-25
        Status: Complete
        Observations: 6 (M+6 to M+1)
        Compression Rate: 0.042/period
        Final Divergence: 0.008
        """
        lines = [f"Cohort: {self.target_period}"]

        # Status
        status = "Complete" if self.is_complete else "Incomplete"
        lines.append(f"Status: {status}")

        # Observation count and horizon range
        if self.n_observations > 0:
            min_h = int(self._data["relative_horizon"].min())
            max_h = int(self._data["relative_horizon"].max())
            horizon_range = f"{horizon_to_label(max_h)} to {horizon_to_label(min_h)}"
            lines.append(f"Observations: {self.n_observations} ({horizon_range})")
        else:
            lines.append("Observations: 0")

        # Compression rate
        try:
            rate = self.compression_rate()
            lines.append(f"Compression Rate: {rate:.4f}/period")
        except InsufficientDataError:
            lines.append("Compression Rate: N/A (insufficient data)")

        # Final divergence
        if self.n_observations > 0:
            final_div = self._data.iloc[-1]["divergence"]
            lines.append(f"Final Divergence: {final_div:.4f}")

        return "\n".join(lines)

    def plot_path(self, ax=None, backend: str | None = None, **kwargs):
        """
        Plot the divergence path for this cohort.

        Convenience wrapper around
        :func:`~py_signals.visualization.cohorts.plot_cohort_paths` for a
        single cohort.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (matplotlib backend only).
        backend : str, optional
            ``"matplotlib"`` or ``"plotly"``. Defaults to the global config.
        **kwargs
            Forwarded to :func:`~py_signals.visualization.cohorts.plot_cohort_paths`.

        Returns
        -------
        matplotlib.axes.Axes or plotly Figure
            The rendered plot.

        Examples
        --------
        >>> ax = cohort.plot_path()
        >>> ax = cohort.plot_path(backend="plotly")
        """
        from py_signals.visualization.cohorts import plot_cohort_paths

        # Wrap this single cohort in a temporary CohortCollection
        tmp_collection = CohortCollection([self])
        return plot_cohort_paths(
            tmp_collection,
            n_recent=1,
            backend=backend,
            **kwargs,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        status = "complete" if self.is_complete else "incomplete"
        return f"Cohort(target_period='{self.target_period}', n_observations={self.n_observations}, {status})"


class CohortCollection:
    """
    Collection of cohorts for aggregate analysis.

    Manages multiple cohorts and provides methods for filtering and analyzing
    convergence patterns across settlement months.

    Parameters
    ----------
    cohorts : list[Cohort]
        List of Cohort objects to manage

    Attributes
    ----------
    n_cohorts : int
        Total number of cohorts in collection
    n_complete : int
        Number of complete cohorts (reached settlement)
    target_periods : list[str]
        List of target periods for all cohorts

    Examples
    --------
    >>> collection = CohortCollection([cohort1, cohort2, cohort3])
    >>> collection.n_cohorts
    3
    >>> collection.n_complete
    2
    >>> complete_only = collection.filter_complete()
    >>> for cohort in complete_only:
    ...     print(cohort.target_period, cohort.compression_rate())
    """

    def __init__(self, cohorts: list[Cohort]) -> None:
        """
        Initialize a CohortCollection.

        Parameters
        ----------
        cohorts : list[Cohort]
            List of Cohort objects to manage
        """
        self._cohorts = list(cohorts)
        # Create a lookup dict for fast access by target_period
        self._cohort_map = {c.target_period: c for c in self._cohorts}

    @classmethod
    def from_panel(cls, panel: DivergencePanel) -> CohortCollection:
        """
        Create a CohortCollection from a DivergencePanel.

        Groups the panel data by target_period to create individual Cohort
        instances, tracking how divergence evolves for each settlement month.

        A panel with a ``group`` column and more than one series is refused:
        cohort identity is ``target_period``, so stacked groups would blend
        unrelated settlement paths.

        Parameters
        ----------
        panel : DivergencePanel
            The divergence panel to convert to cohorts

        Returns
        -------
        CohortCollection
            Collection of cohorts, one per unique target_period

        Raises
        ------
        ConfigurationError
            If the panel stacks more than one ``group`` series.

        Examples
        --------
        >>> collection = CohortCollection.from_panel(divergence_panel)
        >>> collection.n_cohorts
        12
        >>> collection["2025-03"].compression_rate()
        0.042
        """
        from py_signals.core.divergence_panel import DivergencePanel

        if not isinstance(panel, DivergencePanel):
            raise TypeError(f"Expected DivergencePanel, got {type(panel).__name__}")

        df = panel.to_dataframe()

        if len(df) == 0:
            return cls([])

        _refuse_stacked_groups(df, action="filter to one series before as_cohorts().")

        cohorts = []
        for target_period, group_df in df.groupby("target_period"):
            cohort = Cohort(
                target_period=str(target_period),
                data=group_df.copy(),
            )
            cohorts.append(cohort)

        # Sort cohorts by target_period for consistent ordering
        cohorts.sort(key=lambda c: c.target_period)

        return cls(cohorts)

    @property
    def n_cohorts(self) -> int:
        """
        Get total number of cohorts.

        Returns
        -------
        int
            Count of all cohorts in collection
        """
        return len(self._cohorts)

    @property
    def n_complete(self) -> int:
        """
        Get number of complete cohorts.

        Returns
        -------
        int
            Count of cohorts that have reached settlement
        """
        return sum(1 for c in self._cohorts if c.is_complete)

    @property
    def target_periods(self) -> list[str]:
        """
        Get list of target periods.

        Returns
        -------
        list[str]
            List of target period identifiers for all cohorts
        """
        return [c.target_period for c in self._cohorts]

    def __iter__(self) -> Iterator[Cohort]:
        """
        Iterate over cohorts.

        Yields
        ------
        Cohort
            Each cohort in the collection
        """
        return iter(self._cohorts)

    def __getitem__(self, target_period: str) -> Cohort:
        """
        Get cohort by target period.

        Parameters
        ----------
        target_period : str
            Target period identifier

        Returns
        -------
        Cohort
            Cohort for the specified target period

        Raises
        ------
        KeyError
            If target period not found in collection
        """
        if target_period not in self._cohort_map:
            raise KeyError(
                f"Target period '{target_period}' not found in collection. "
                f"Available periods: {list(self._cohort_map.keys())}"
            )
        return self._cohort_map[target_period]

    def __len__(self) -> int:
        """
        Get number of cohorts.

        Returns
        -------
        int
            Count of cohorts in collection
        """
        return self.n_cohorts

    def filter_complete(self) -> CohortCollection:
        """
        Return only completed cohorts.

        Returns
        -------
        CohortCollection
            New collection containing only cohorts that have reached settlement

        Examples
        --------
        >>> complete = collection.filter_complete()
        >>> complete.n_cohorts
        2
        >>> all(c.is_complete for c in complete)
        True
        """
        complete_cohorts = [c for c in self._cohorts if c.is_complete]
        return CohortCollection(complete_cohorts)

    def filter_incomplete(self) -> CohortCollection:
        """
        Return only incomplete cohorts.

        Returns
        -------
        CohortCollection
            New collection containing only cohorts still converging to settlement

        Examples
        --------
        >>> incomplete = collection.filter_incomplete()
        >>> incomplete.n_cohorts
        1
        >>> all(not c.is_complete for c in incomplete)
        True
        """
        incomplete_cohorts = [c for c in self._cohorts if not c.is_complete]
        return CohortCollection(incomplete_cohorts)

    def by_horizon_count(self, min_horizons: int) -> CohortCollection:
        """
        Filter cohorts with at least N horizon observations.

        Parameters
        ----------
        min_horizons : int
            Minimum number of unique horizons required

        Returns
        -------
        CohortCollection
            New collection containing only cohorts with sufficient horizons

        Raises
        ------
        InsufficientDataError
            If no cohorts have the required number of horizons

        Examples
        --------
        >>> rich_data = collection.by_horizon_count(5)
        >>> all(len(c.horizons) >= 5 for c in rich_data)
        True
        """
        filtered = [c for c in self._cohorts if len(c.horizons) >= min_horizons]
        if len(filtered) == 0:
            raise InsufficientDataError(
                "Filtering produced an empty CohortCollection. "
                "Check your filter criteria — no cohorts matched the condition."
            )
        return CohortCollection(filtered)

    def mean_path(self) -> pd.DataFrame:
        """
        Compute mean convergence path across all complete cohorts.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - relative_horizon: Horizon index
            - mean_divergence: Mean divergence at this horizon
            - std_divergence: Standard deviation at this horizon
            - n_cohorts: Number of cohorts with data at this horizon

        Examples
        --------
        >>> mean_df = collection.mean_path()
        >>> mean_df.columns.tolist()
        ['relative_horizon', 'mean_divergence', 'std_divergence', 'n_cohorts']
        """
        complete = self.filter_complete()

        if complete.n_cohorts == 0:
            # Keep numeric dtypes on the empty frame: object-dtype columns make
            # downstream plotting (e.g. matplotlib fill_between) raise TypeError.
            return pd.DataFrame(
                columns=[
                    "relative_horizon",
                    "mean_divergence",
                    "std_divergence",
                    "n_cohorts",
                ]
            ).astype(
                {
                    "relative_horizon": "int64",
                    "mean_divergence": "float64",
                    "std_divergence": "float64",
                    "n_cohorts": "int64",
                }
            )

        # Collect divergences at each horizon
        horizon_data: dict[int, list[float]] = {}

        for cohort in complete:
            for h in cohort.horizons:
                div = cohort.divergence_at_horizon(h)
                if div is not None:
                    if h not in horizon_data:
                        horizon_data[h] = []
                    horizon_data[h].append(div)

        # Build result DataFrame
        rows = []
        for h in sorted(horizon_data.keys()):
            divs = horizon_data[h]
            rows.append(
                {
                    "relative_horizon": h,
                    "mean_divergence": float(np.mean(divs)),
                    "std_divergence": (
                        float(np.std(divs, ddof=1)) if len(divs) > 1 else 0.0
                    ),
                    "n_cohorts": len(divs),
                }
            )

        return pd.DataFrame(rows)

    def analyze_convergence(
        self,
        horizons: range = range(1, 7),
        metrics: list[str] | None = None,
        min_cohorts: int = 10,
        convergence_threshold: float = 0.5,
        *,
        absolute_threshold: float | None = None,
    ) -> ConvergenceAnalysis:
        """
        Analyze convergence patterns across cohorts.

        Parameters
        ----------
        horizons : range, default range(1, 7)
            Horizons to analyze (default: M+1 through M+6)
        metrics : list[str], optional
            Reserved. Must be omitted (``None``); providing a value raises
            :class:`~py_signals.exceptions.ConfigurationError` because
            custom metric selection is not implemented.
        min_cohorts : int, default 10
            Minimum cohorts required for analysis
        convergence_threshold : float, default 0.5
            **Absolute** settlement-convergence band in panel units. Prefer
            ``absolute_threshold=``. This is not the relative fraction used by
            :func:`~py_signals.analysis.bayesian.posterior_convergence_probability`.
        absolute_threshold : float, optional
            Preferred alias for ``convergence_threshold``.

        Returns
        -------
        ConvergenceAnalysis
            Analysis results object

        Raises
        ------
        InsufficientDataError
            If fewer than min_cohorts available
        ConfigurationError
            If ``metrics`` is not ``None``

        Examples
        --------
        >>> convergence = cohort_collection.analyze_convergence(
        ...     horizons=range(1, 7),
        ...     min_cohorts=10
        ... )
        >>> print(convergence.summary())
        Convergence Analysis: n=48 completed cohorts
        ...
        """
        from py_signals.analysis.convergence import ConvergenceAnalysis
        from py_signals.exceptions import ConfigurationError

        if metrics is not None:
            raise ConfigurationError(
                "metrics= is not implemented; omit this argument. "
                "HorizonMetrics always includes mean_divergence, compression_rate, "
                "directional_consistency, and pct_converged "
                "(settlement-level rate repeated on every horizon row).",
                parameter="metrics",
            )

        # Check minimum cohorts requirement
        complete_cohorts = self.filter_complete()
        if complete_cohorts.n_cohorts < min_cohorts:
            raise InsufficientDataError(
                "Insufficient complete cohorts for analysis",
                required=min_cohorts,
                actual=complete_cohorts.n_cohorts,
            )

        if absolute_threshold is not None:
            convergence_threshold = absolute_threshold
        return ConvergenceAnalysis.from_cohorts(
            cohorts=self,
            horizons=horizons,
            convergence_threshold=convergence_threshold,
        )

    def find_similar(
        self,
        target_period: str,
        *,
        metric: str = "initial_divergence",
        n: int = 5,
    ) -> CohortCollection:
        """
        Find cohorts most similar to a focal cohort.

        Searches the collection for cohorts whose convergence behavior most
        closely resembles the focal cohort, ranked by the chosen similarity
        metric.

        Parameters
        ----------
        target_period : str
            The focal cohort's target period.
        metric : str, default "initial_divergence"
            Similarity metric:

            - ``'initial_divergence'``: absolute difference in mean divergence
              at the maximum horizon.
            - ``'compression_rate'``: absolute difference in compression rate
              (slope of divergence vs. horizon).
            - ``'mean_divergence'``: absolute difference in mean of all
              divergence values.
        n : int, default 5
            Number of similar cohorts to return.

        Returns
        -------
        CohortCollection
            A new CohortCollection containing the *n* most similar cohorts
            (excluding the focal cohort).

        Raises
        ------
        KeyError
            If *target_period* is not in the collection.
        InsufficientDataError
            If fewer than 2 cohorts are available for comparison.
        ValueError
            If *metric* is not one of the supported values.

        Examples
        --------
        >>> similar = collection.find_similar("2025-03", metric="compression_rate", n=3)
        >>> similar.n_cohorts
        3
        >>> all(c.target_period != "2025-03" for c in similar)
        True
        """
        valid_metrics = {"initial_divergence", "compression_rate", "mean_divergence"}
        if metric not in valid_metrics:
            raise ValueError(
                f"metric must be one of {sorted(valid_metrics)!r}, got {metric!r}"
            )

        # Retrieve the focal cohort (raises KeyError if missing)
        focal = self[target_period]

        # Build candidate pool — all other cohorts
        candidates = [c for c in self._cohorts if c.target_period != target_period]
        if len(candidates) < 1:
            raise InsufficientDataError(
                "Need at least 2 cohorts in the collection to find similar cohorts",
                required=2,
                actual=1,
            )

        # Pre-compute focal metric value
        focal_value = self._compute_similarity_value(focal, metric)
        if focal_value is None:
            raise InsufficientDataError(
                f"Focal cohort '{target_period}' does not have enough data "
                f"to compute '{metric}'"
            )

        # Score each candidate
        scored: list[tuple[Cohort, float]] = []
        for candidate in candidates:
            candidate_value = self._compute_similarity_value(candidate, metric)
            if candidate_value is None:
                continue
            distance = abs(focal_value - candidate_value)
            scored.append((candidate, distance))

        if not scored:
            raise InsufficientDataError(
                f"No comparable cohorts found — none have enough data to compute '{metric}'"
            )

        # Sort by distance (ascending) and take top n
        scored.sort(key=lambda x: x[1])
        similar_cohorts = [c for c, _ in scored[:n]]

        return CohortCollection(similar_cohorts)

    @staticmethod
    def _compute_similarity_value(cohort: Cohort, metric: str) -> float | None:
        """
        Compute a scalar metric value for a cohort used in similarity ranking.

        Parameters
        ----------
        cohort : Cohort
            The cohort to compute the value for.
        metric : str
            One of 'initial_divergence', 'compression_rate', 'mean_divergence'.

        Returns
        -------
        float or None
            The metric value, or None if the cohort lacks sufficient data.
        """
        path = cohort.convergence_path
        if len(path) == 0:
            return None

        if metric == "initial_divergence":
            # Mean divergence at the maximum (earliest) horizon
            max_h = path["relative_horizon"].max()
            at_max = path[path["relative_horizon"] == max_h]["divergence"]
            return float(at_max.mean())

        elif metric == "compression_rate":
            try:
                return cohort.compression_rate()
            except InsufficientDataError:
                return None

        elif metric == "mean_divergence":
            return float(path["divergence"].mean())

        return None  # pragma: no cover

    def summary(self) -> str:
        """
        Generate a human-readable summary of the collection.

        Returns
        -------
        str
            Multi-line summary string

        Examples
        --------
        >>> print(collection.summary())
        Cohort Collection Summary
        Total Cohorts: 10
        Complete: 8 (80.0%)
        Incomplete: 2 (20.0%)
        Periods: 2024-01 to 2024-10

        Average Compression Rate (complete): 0.038/period
        """
        lines = ["Cohort Collection Summary"]
        lines.append(f"Total Cohorts: {self.n_cohorts}")

        if self.n_cohorts > 0:
            complete_pct = (self.n_complete / self.n_cohorts) * 100
            incomplete_pct = 100 - complete_pct
            lines.append(f"Complete: {self.n_complete} ({complete_pct:.1f}%)")
            lines.append(
                f"Incomplete: {self.n_cohorts - self.n_complete} ({incomplete_pct:.1f}%)"
            )

            # Period range
            periods = sorted(self.target_periods)
            if periods:
                lines.append(f"Periods: {periods[0]} to {periods[-1]}")

            # Average compression rate for complete cohorts
            complete_cohorts = [c for c in self._cohorts if c.is_complete]
            if complete_cohorts:
                compression_rates = []
                for c in complete_cohorts:
                    try:
                        rate = c.compression_rate()
                        compression_rates.append(rate)
                    except InsufficientDataError:
                        pass

                if compression_rates:
                    avg_rate = np.mean(compression_rates)
                    lines.append("")
                    lines.append(
                        f"Average Compression Rate (complete): {avg_rate:.4f}/period"
                    )

        return "\n".join(lines)

    def get_horizon_values(self, horizon: int) -> np.ndarray:
        """
        Return raw divergence values across all cohorts at a given horizon.

        Parameters
        ----------
        horizon : int
            Relative horizon to collect values for.

        Returns
        -------
        np.ndarray
            Array of divergence values, one per cohort that has data at
            the requested horizon. Empty array if no cohort has data.
        """
        values = []
        for cohort in self._cohorts:
            div = cohort.divergence_at_horizon(horizon)
            if div is not None:
                values.append(div)
        return np.array(values, dtype=float)

    def plot_paths(
        self,
        n_recent: int = 10,
        highlight: str | list[str] | None = None,
        ax=None,
        backend: str | None = None,
        **kwargs,
    ):
        """
        Spaghetti plot of convergence paths across multiple cohorts.

        Convenience method that delegates to
        :func:`~py_signals.visualization.cohorts.plot_cohort_paths`.

        Parameters
        ----------
        n_recent : int, default 10
            Number of most recent complete cohorts to show.
        highlight : str or list[str], optional
            Target period(s) to highlight (e.g., ``"2025-03"``).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on (matplotlib backend only).
        backend : str, optional
            ``"matplotlib"`` or ``"plotly"``.
        **kwargs
            Forwarded to
            :func:`~py_signals.visualization.cohorts.plot_cohort_paths`.

        Returns
        -------
        matplotlib.figure.Figure or plotly Figure
            The rendered spaghetti plot.

        Examples
        --------
        >>> fig = cohorts.plot_paths(n_recent=15, color_by="outcome")
        >>> fig = cohorts.plot_paths(highlight="2025-03", backend="plotly")
        """
        from py_signals.visualization.cohorts import plot_cohort_paths

        return plot_cohort_paths(
            self,
            n_recent=n_recent,
            highlight=highlight,
            backend=backend,
            **kwargs,
        )

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"CohortCollection(n_cohorts={self.n_cohorts}, "
            f"n_complete={self.n_complete})"
        )
