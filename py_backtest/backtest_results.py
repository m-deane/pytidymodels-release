"""
Results from backtesting workflows with data vintages.

Provides BacktestResults class for analyzing and comparing backtest performance
across vintages, including vintage drift and revision impact analysis.

Enhanced with:
- Proper revision impact comparison (compare_vintage_vs_final)
- Revision magnitude analysis (analyze_revision_magnitude, detect_revision_outliers)
- Statistical significance testing (diebold_mariano_test: DM/HLN on per-prediction
  losses; test_model_significance: approximate fold-level paired t-test)
- Confidence intervals (compute_confidence_intervals)
- Performance monitoring (detect_performance_degradation)
- Additional visualizations (residual diagnostics, forecast vs actual, comparison matrix)
"""

from typing import Union, Optional, List, Dict, Any, Tuple
import pandas as pd
import numpy as np
import warnings
from scipy import stats

from py_backtest.vintage_utils import _resolve_date_column, _resolve_renamed_arg
from py_yardstick.directions import resolve_metric_direction


def _maximize_for(metric: str, maximize: Optional[bool]) -> bool:
    """Resolve ranking direction: an explicit bool wins, ``None`` infers from the metric."""
    if maximize is not None:
        return bool(maximize)
    # user code -> public method -> _maximize_for -> resolve_metric_direction
    return resolve_metric_direction(metric, stacklevel=4) == "maximize"


def _worsening_pct(hist_avg: float, recent_avg: float, maximize: bool) -> float:
    """
    Percent by which performance worsened from `hist_avg` to `recent_avg`.

    Positive means worse in either direction: a rise for a minimise metric,
    a fall for a maximise metric. Both are measured against the magnitude of
    the baseline, so a negative baseline (AIC/BIC, R-squared below zero) keeps
    the sign convention. A zero baseline keeps the `_degradation_pct`
    semantics: +/-inf for any nonzero move.
    """
    if pd.isna(hist_avg) or pd.isna(recent_avg):
        return np.nan
    worse_by = (hist_avg - recent_avg) if maximize else (recent_avg - hist_avg)
    if hist_avg != 0:
        return (worse_by / abs(hist_avg)) * 100
    if recent_avg == 0:
        return 0.0
    return np.inf if worse_by > 0 else -np.inf


def _degradation_pct(hist_avg: float, recent_avg: float) -> float:
    """
    Percent change from `hist_avg` to `recent_avg`, robust to a zero baseline.

    The plain `(recent - hist) / hist * 100` formula is undefined when
    `hist_avg == 0`. Collapsing that case to a hard-coded 0% (the previous
    behavior) silently reports "no degradation" no matter how large
    `recent_avg` has become, which defeats the point of a degradation
    monitor. Instead, a zero historical baseline with any nonzero recent
    value is treated as an unbounded (infinite) relative change, signed by
    the direction of the move — this still compares as `> threshold_pct`
    for any finite threshold, so `is_degraded`/`has_degradation` fire
    correctly instead of being masked.
    """
    if pd.isna(hist_avg) or pd.isna(recent_avg):
        return np.nan
    if hist_avg != 0:
        return ((recent_avg - hist_avg) / hist_avg) * 100
    if recent_avg == 0:
        return 0.0
    return np.inf if recent_avg > hist_avg else -np.inf


def wilson_interval(successes, n, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (lower, upper); (nan, nan) if n == 0."""
    if n is None or n <= 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(0.5 + confidence / 2.0)
    p = successes / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def directional_accuracy(truth, estimate, reference) -> pd.DataFrame:
    """
    Directional accuracy of ``estimate`` versus a ``reference`` (e.g. the forward price).

    A prediction scores a hit when ``sign(estimate - reference) == sign(truth - reference)``.
    Observations where either sign is zero or any input is NaN are not scored.

    Returns a yardstick-style one-row DataFrame ``metric='directional_accuracy'``,
    ``value`` (hit rate, NaN if nothing scored) plus ``n`` scored observations.
    Note: ``BacktestResults.compute_horizon_metrics`` calls metrics as ``f(truth, estimate)``
    and cannot supply a reference; use
    :meth:`BacktestResults.compute_directional_accuracy` for per-horizon / per-as-of tables.
    """
    t = np.asarray(truth, dtype=float)
    e = np.asarray(estimate, dtype=float)
    r = np.asarray(reference, dtype=float)
    st, se = np.sign(t - r), np.sign(e - r)
    ok = np.isfinite(st) & np.isfinite(se) & (st != 0) & (se != 0)
    n = int(ok.sum())
    value = float((st[ok] == se[ok]).mean()) if n else float("nan")
    return pd.DataFrame({"metric": ["directional_accuracy"], "value": [value], "n": [n]})


def _is_workflowset_results(obj: Any) -> bool:
    """True for a ``WorkflowSetResults``-shaped object (duck-typed: py_backtest must not
    import py_workflowsets): a list of per-workflow dicts keyed by ``wflow_id`` plus a
    ``collect_metrics`` method."""
    rows = getattr(obj, "results", None)
    return (
        isinstance(rows, list)
        and callable(getattr(obj, "collect_metrics", None))
        and all(isinstance(r, dict) and "wflow_id" in r for r in rows)
    )


def _group_cols(group_by: Optional[Union[str, List[str]]]) -> List[str]:
    if group_by is None:
        return []
    return [group_by] if isinstance(group_by, str) else list(group_by)


def _finish_figure(fig, figsize, show):
    """Apply an optional ``figsize`` (inches, 100 px per inch) to a plotly figure, then show it."""
    if figsize is not None:
        width_in, height_in = figsize
        fig.update_layout(width=int(round(width_in * 100)), height=int(round(height_in * 100)))
    if show:
        fig.show()
    return fig


_RANK_TYPES = ("wide", "long")


def _check_rank_type(type):
    """Raise ``ValueError`` unless ``type`` is exactly ``'long'`` or ``'wide'``."""
    if type not in _RANK_TYPES:
        raise ValueError(f"type must be 'long' or 'wide', got {type!r}")


class BacktestResults:
    """
    Results from backtesting workflows with data vintages.

    Similar to WorkflowSetResults but with vintage-specific analysis methods
    for evaluating forecast accuracy with point-in-time data.

    Attributes:
        results: Dictionary mapping workflow IDs to per-fold results
        workflow_ids: List of workflow IDs
        errors: Dictionary mapping workflow IDs that failed to fit to their
            error message. Populated regardless of ``suppress_warnings`` so
            failed workflows are never silently absent from the result set.

    Methods:
        collect_metrics: Collect metrics across vintages
        tidy: Long per-vintage metric frame (broom-style)
        glance: One row per workflow (fold and error counts)
        rank_results: Rank workflows by performance (``type="wide"`` or ``"long"``)
        best_value: Rank-1 mean of a metric as a float
        extract_best_workflow: Get best workflow ID
        analyze_vintage_drift: Analyze accuracy degradation over time
        analyze_forecast_horizon: Analyze performance by forecast horizon
        compare_vintage_vs_final: Compare vintage vs final data performance
        collect_predictions: Collect predictions from all workflows
        importance_over_vintages: Predictor importance per vintage; refits every
            workflow on every vintage (needs the stored ``workflows``/``resamples``)
        sensitivity: ``py_sensitivity`` over the stored fold fits (needs
            ``fit_backtests(..., keep_fits=True)``)

    Additional attributes:
        workflows: ``{wflow_id: Workflow}``, the unfitted input workflows, or
            ``None`` for a result pickled before they were stored.
        resamples: The ``VintageCV`` the backtest ran on, or ``None`` as above.
            A pickled result now carries both, including the vintage panel.

    Example:
        >>> results = wf_set.fit_backtests(vintage_cv, metrics)
        >>> top_models = results.rank_results("rmse", n=5)
        >>> drift = results.analyze_vintage_drift("rmse")
        >>> results.errors  # {wflow_id: error message} for any workflow that failed to fit
    """

    def __setstate__(self, state):
        # Objects pickled before ``date_col`` existed used the literal "date".
        state.setdefault("date_col", "date")
        # Objects pickled before workflows/resamples were stored hold neither.
        state.setdefault("workflows", None)
        state.setdefault("resamples", None)
        self.__dict__.update(state)

    def __init__(
        self,
        results: dict,
        errors: Optional[Dict[str, str]] = None,
        date_column: Optional[str] = None,
        *,
        date_col: Optional[str] = None,
        workflows: Optional[Dict[str, Any]] = None,
        resamples: Optional[Any] = None,
    ):
        """
        Initialize BacktestResults.

        Args:
            results: Dictionary mapping workflow IDs to fold results
                Format: {wflow_id: {"folds": [...], "metrics": DataFrame}}
            errors: Optional dictionary mapping workflow IDs that failed to
                fit to their error message. Defaults to an empty dict when
                omitted.
            date_column: Name of the observation-date column in the stored
                predictions (``VintageCV.date_col``). Defaults to ``"date"``.
            date_col: Deprecated alias for ``date_column``. Emits
                :class:`DeprecationWarning` when used.
            workflows: Optional ``{wflow_id: Workflow}`` of the unfitted input
                workflows, stored by ``fit_backtests`` for
                :meth:`importance_over_vintages`.
            resamples: Optional ``VintageCV`` the backtest ran on, stored by
                ``fit_backtests`` for :meth:`importance_over_vintages`.
        """
        date_column = _resolve_date_column(
            "BacktestResults()", date_column, date_col, required=False
        )
        self.workflows = workflows
        self.resamples = resamples
        self.date_col = date_column if date_column is not None else "date"
        self.results = results
        self.workflow_ids = list(results.keys())
        self.errors = errors if errors is not None else {}

    def collect_metrics(self, by_vintage: bool = True, summarize: bool = False) -> pd.DataFrame:
        """
        Collect metrics across vintages.

        Args:
            by_vintage: If True, return per-vintage metrics; if False, average
            summarize: If True, compute mean/std across vintages

        Returns:
            DataFrame with columns:
            - wflow_id: Workflow identifier
            - vintage_date: Vintage date (if by_vintage=True)
            - metric: Metric name (rmse, mae, etc.)
            - value: Metric value
            - n_obs: Number of test observations
            - forecast_horizon: Horizon for this fold (if available)

        Example:
            >>> metrics = results.collect_metrics(by_vintage=True)
            >>> print(metrics.head())
            wflow_id              vintage_date  metric  value   n_obs
            prep_1_linear_reg_1   2023-01-01   rmse    5.2     90
            prep_1_linear_reg_1   2023-01-01   mae     4.1     90
        """
        all_metrics = []

        for wflow_id, wf_results in self.results.items():
            folds = wf_results["folds"]

            for fold in folds:
                fold_metrics = fold["metrics"]
                vintage_info = fold["vintage_info"]

                # Add metadata
                fold_metrics = fold_metrics.copy()
                fold_metrics["wflow_id"] = wflow_id
                fold_metrics["vintage_date"] = vintage_info["vintage_date"]
                fold_metrics["n_obs"] = vintage_info["n_test_obs"]
                fold_metrics["forecast_horizon"] = vintage_info["forecast_horizon"]

                all_metrics.append(fold_metrics)

        # Combine all metrics
        if not all_metrics:
            return pd.DataFrame(
                columns=["wflow_id", "vintage_date", "metric", "value", "n_obs", "forecast_horizon"]
            )
        metrics_df = pd.concat(all_metrics, ignore_index=True)

        if summarize:
            # Compute mean and std across vintages
            if by_vintage:
                # Group by workflow and vintage
                summary = (
                    metrics_df.groupby(["wflow_id", "vintage_date", "metric"])["value"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                )
            else:
                # Group by workflow and metric only
                summary = (
                    metrics_df.groupby(["wflow_id", "metric"])["value"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                )
                summary.rename(columns={"count": "n_vintages"}, inplace=True)

            return summary
        elif not by_vintage:
            # Average across vintages
            averaged = metrics_df.groupby(["wflow_id", "metric"])["value"].mean().reset_index()
            return averaged
        else:
            # Return per-vintage metrics
            return metrics_df

    def importance_over_vintages(
        self,
        wflow_id: Optional[str] = None,
        method: str = "pfi",
        groups: Optional[Dict[str, Any]] = None,
        n_repeats: int = 5,
        metric: Optional[str] = None,
        random_state: Optional[int] = 42,
    ) -> pd.DataFrame:
        """
        Predictor importance on every vintage's point-in-time test window.

        Cost: this **refits every selected workflow on every vintage's analysis
        set** (one extra backtest per call, plus ``n_repeats`` permutations per
        vintage). It never reuses or scores the fold fits from
        ``fit_backtests`` on their own training rows. Use :meth:`sensitivity`
        with ``keep_fits=True`` to score the fits that were backtested.

        The point-in-time guard of ``importance_over_resamples`` applies: a
        vintage whose test predictors are all constant or blank (for
        ``future_predictors='persistence'`` or ``'unavailable'``) raises
        ``SensitivityError`` instead of returning zeros.

        Args:
            wflow_id: One workflow id, or ``None`` for every successful workflow.
            method: ``"pfi"``, ``"lofo"`` or ``"shap"``
                (see ``py_sensitivity.importance_over_resamples``).
            groups: ``{"name": [columns...]}`` scored together as one variable.
            n_repeats: Permutation repeats for ``method="pfi"``.
            metric: Sklearn-style score name; ``None`` uses R-squared.
            random_state: Seed for permutation draws.

        Returns:
            Long frame ``[wflow_id, split_id, window_start, window_end,
            variable, rank, metric, value]`` with ``metric == "importance"``,
            ordered by workflow, split, then rank.

        Raises:
            ValueError: For an unknown ``wflow_id`` (the message lists the known
                ids), when no workflow fitted successfully, or when this result
                predates stored workflows and resamples (refit with
                ``fit_backtests``).
            SensitivityError: From the point-in-time guard.
        """
        if self.workflows is None or self.resamples is None:
            raise ValueError(
                "This BacktestResults predates stored workflows and resamples, so "
                "importance_over_vintages() cannot refit them. Refit with "
                "WorkflowSet.fit_backtests(...) and call it on the new result."
            )
        known = [wid for wid in self.workflow_ids if wid in self.workflows]
        if wflow_id is not None and wflow_id not in known:
            raise ValueError("Unknown wflow_id %r. Known ids: %s" % (wflow_id, known))
        selected = known if wflow_id is None else [wflow_id]
        if not selected:
            raise ValueError(
                "No workflow in this backtest fitted successfully, so there is nothing to "
                "refit per vintage. Errors: %s" % (self.errors or "none recorded")
            )

        from py_sensitivity import importance_over_resamples

        columns = [
            "wflow_id",
            "split_id",
            "window_start",
            "window_end",
            "variable",
            "rank",
            "metric",
            "value",
        ]
        frames = []
        for wid in selected:
            stability = importance_over_resamples(
                self.workflows[wid],
                self.resamples,
                method=method,
                groups=groups,
                n_repeats=n_repeats,
                metric=metric,
                random_state=random_state,
            )
            detail = stability.detail
            frame = pd.DataFrame(
                {
                    "wflow_id": wid,
                    "split_id": detail["split_id"].to_numpy(),
                    "window_start": detail["window_start"].to_numpy(),
                    "window_end": detail["window_end"].to_numpy(),
                    "variable": detail["variable"].to_numpy(),
                    "rank": detail["rank"].to_numpy(),
                    "metric": "importance",
                    "value": detail["importance"].to_numpy(dtype=float),
                }
            )
            frames.append(frame[columns])
        if not frames:
            return pd.DataFrame(columns=columns)
        return pd.concat(frames, ignore_index=True)

    def sensitivity(
        self,
        method: str = "pfi",
        wflow_id: Optional[str] = None,
        variables: Optional[List[str]] = None,
        caveats: bool = True,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Run ``py_sensitivity.sensitivity`` on the fits this backtest kept.

        Needs ``fit_backtests(..., keep_fits=True)``. Each vintage's fit is
        scored on the point-in-time test frame it was evaluated on, never on
        its training rows. Unlike :meth:`importance_over_vintages` this does
        not refit anything.

        Args:
            method: Any method ``py_sensitivity.sensitivity`` accepts on that fit
                and test frame (``"pfi"``, ``"oat"``, ``"pdp"``, ...).
            wflow_id: One workflow id, or ``None`` for every workflow.
            variables: User-facing variable names to score; ``None`` = all.
            caveats: Forwarded to ``sensitivity``; the per-fold caveats are
                collected in ``attrs['caveats']``.
            **kwargs: Method options forwarded to ``sensitivity``
                (``n_repeats``, ``random_state``, ``perturb``, ...).

        Returns:
            Long frame whose first columns are ``[wflow_id, fold_idx,
            vintage_date, feature, metric, value]``: one row per fold, feature
            and numeric score column (``importance``, ``importance_std``, ...).
            ``out.attrs['caveats']`` lists ``{wflow_id, fold_idx, **caveat}``.

        Raises:
            ValueError: When no fold holds a fit (a default result or an old
                pickle; refit with ``keep_fits=True``) or for an unknown
                ``wflow_id``.
            SensitivityError: From the point-in-time guard, or from the method,
                with ``wflow_id`` and ``fold_idx`` added to the message.
        """
        from py_backtest.stored_sensitivity import no_fits_error, stored_fit_sensitivity

        if wflow_id is not None and wflow_id not in self.results:
            raise ValueError("Unknown wflow_id %r. Known ids: %s" % (wflow_id, self.workflow_ids))
        selected = self.workflow_ids if wflow_id is None else [wflow_id]
        entries = [
            ({"wflow_id": wid}, fold) for wid in selected for fold in self.results[wid]["folds"]
        ]
        if not entries:
            raise no_fits_error("BacktestResults")
        return stored_fit_sensitivity(
            entries,
            ["wflow_id"],
            "BacktestResults",
            method,
            variables,
            caveats,
            kwargs,
        )

    def tidy(self) -> pd.DataFrame:
        """
        Long per-vintage metric frame (broom-style ``tidy``).

        Same rows and values as ``collect_metrics(by_vintage=True)``, with the
        columns in a fixed order. Workflows that failed to fit have no rows.

        Returns
        -------
        pandas.DataFrame
            Columns ``wflow_id``, ``vintage_date``, ``metric``, ``value``,
            ``n_obs``, ``forecast_horizon``; one row per workflow, vintage and
            metric.

        Examples
        --------
        >>> results.tidy().head()  # doctest: +SKIP
        """
        cols = ["wflow_id", "vintage_date", "metric", "value", "n_obs", "forecast_horizon"]
        return self.collect_metrics(by_vintage=True, summarize=False)[cols].reset_index(drop=True)

    def glance(self) -> pd.DataFrame:
        """
        One row per workflow (broom-style ``glance``).

        Returns
        -------
        pandas.DataFrame
            Columns ``wflow_id``, ``n_vintages``, ``n_errors``, ``date_col``.
            Every workflow in ``results`` and in ``errors`` appears once. A
            fitted workflow has ``n_errors=0`` and ``n_vintages`` equal to its
            fold count; a failed workflow has ``n_vintages=0`` and
            ``n_errors=1``.

        Examples
        --------
        >>> results.glance()  # doctest: +SKIP
        """
        rows = []
        for wflow_id, wf_results in self.results.items():
            rows.append(
                {
                    "wflow_id": wflow_id,
                    "n_vintages": len(wf_results["folds"]),
                    "n_errors": 1 if wflow_id in self.errors else 0,
                    "date_col": self.date_col,
                }
            )
        for wflow_id in self.errors:
            if wflow_id not in self.results:
                rows.append(
                    {
                        "wflow_id": wflow_id,
                        "n_vintages": 0,
                        "n_errors": 1,
                        "date_col": self.date_col,
                    }
                )
        return pd.DataFrame(rows, columns=["wflow_id", "n_vintages", "n_errors", "date_col"])

    def best_value(self, metric: str, maximize: Optional[bool] = None) -> float:
        """
        Rank-1 mean of ``metric`` across vintages.

        Parameters
        ----------
        metric : str
            Metric to rank by (e.g. ``"rmse"``).
        maximize : bool, optional
            Direction override, as in :meth:`rank_results`.

        Returns
        -------
        float
            ``rank_results(metric, n=1, maximize=maximize)["mean_<metric>"]``
            for the top workflow.

        Raises
        ------
        ValueError
            If ``metric`` is not in the results.

        Examples
        --------
        >>> results.best_value("rmse")  # doctest: +SKIP
        """
        ranked = self.rank_results(metric, n=1, maximize=maximize)
        return float(ranked[f"mean_{metric}"].iloc[0])

    def rank_results(
        self,
        metric: str,
        by_vintage: bool = False,
        n: int = 5,
        maximize: Optional[bool] = None,
        type: str = "wide",
    ) -> pd.DataFrame:
        """
        Rank workflows by performance.

        Args:
            metric: Metric to rank by (e.g., "rmse", "mae")
            by_vintage: If True, rank separately per vintage
            n: Number of top workflows to return
            maximize: If True, sort descending (for metrics where higher is better,
                e.g., R-squared). If False, sort ascending (for error metrics like
                RMSE, MAE). If None (default), the direction is resolved from the
                metric name via ``py_yardstick.resolve_metric_direction``; an
                explicit bool always wins.
            type: ``"wide"`` (default) returns the metric-named columns shown
                below. ``"long"`` returns ``rank, wflow_id, metric, mean,
                std_err, n`` (``std_err = std / sqrt(n)`` across vintages), or
                ``rank, wflow_id, vintage_date, metric, value`` when
                ``by_vintage=True``. Any other value raises ``ValueError``.

        Returns:
            DataFrame with top N workflows ranked by metric

        Example:
            >>> top_models = results.rank_results("rmse", n=5)
            >>> print(top_models)
            rank  wflow_id              mean_rmse  std_rmse  n_vintages
            1     prep_3_rand_forest_2  4.8        0.3       12
            2     prep_2_linear_reg_2   5.1        0.4       12
        """
        _check_rank_type(type)

        # Always collect per-vintage metrics so the by_vintage=False summary
        # (std, n_vintages) is computed across vintages rather than over an
        # already-averaged single row per workflow.
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)

        # Filter to requested metric
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        if len(metric_data) == 0:
            raise ValueError(
                f"Metric '{metric}' not found in results. "
                f"Available metrics: {metrics_df['metric'].unique()}"
            )
        maximize = _maximize_for(metric, maximize)

        if by_vintage:
            # Rank separately per vintage
            ranked = []
            for vintage_date in metric_data["vintage_date"].unique():
                vintage_data = metric_data[metric_data["vintage_date"] == vintage_date]
                vintage_ranked = (
                    vintage_data.sort_values("value", ascending=not maximize).head(n).copy()
                )
                vintage_ranked["rank"] = range(1, len(vintage_ranked) + 1)
                vintage_ranked["vintage_date"] = vintage_date
                ranked.append(vintage_ranked[["rank", "wflow_id", "vintage_date", "value"]])

            result = pd.concat(ranked, ignore_index=True)
            if type == "long":
                result.insert(3, "metric", metric)
                return result
            result.rename(columns={"value": f"{metric}"}, inplace=True)
        else:
            # Rank by average across vintages
            summary = (
                metric_data.groupby("wflow_id")["value"].agg(["mean", "std", "count"]).reset_index()
            )
            summary.rename(columns={"count": "n_vintages"}, inplace=True)

            # Sort by mean value
            summary = summary.sort_values("mean", ascending=not maximize).head(n).copy()
            summary["rank"] = range(1, len(summary) + 1)

            if type == "long":
                long = summary[["rank", "wflow_id"]].copy()
                long["metric"] = metric
                long["mean"] = summary["mean"]
                long["std_err"] = summary["std"] / np.sqrt(summary["n_vintages"])
                long["n"] = summary["n_vintages"]
                return long.reset_index(drop=True)

            # Reorder columns
            result = summary[["rank", "wflow_id", "mean", "std", "n_vintages"]]
            result.rename(columns={"mean": f"mean_{metric}", "std": f"std_{metric}"}, inplace=True)

        return result

    def extract_best_workflow(
        self, metric: str, by_vintage: bool = False, maximize: Optional[bool] = None
    ) -> Union[Tuple[str, pd.Series], pd.DataFrame]:
        """
        Extract best workflow ID and its metrics.

        Args:
            metric: Metric to optimize
            by_vintage: If True, return best per vintage
            maximize: True if higher is better, False if lower is better, None
                (default) to infer from the metric name. An explicit bool wins.

        Returns:
            If by_vintage=False: Tuple of (wflow_id, metrics_row) where
                metrics_row is a pandas Series with rank, mean, std, n_vintages
            If by_vintage=True: DataFrame with best workflow per vintage

        Example:
            >>> best_id, best_metrics = results.extract_best_workflow("rmse")
            >>> print(best_id)
            'prep_3_rand_forest_2'
        """
        ranked = self.rank_results(metric, by_vintage=by_vintage, n=1, maximize=maximize)

        if by_vintage:
            return ranked[["vintage_date", "wflow_id", metric]]
        else:
            best_row = ranked.iloc[0]
            return best_row["wflow_id"], best_row

    def analyze_vintage_drift(self, metric: str = "rmse") -> pd.DataFrame:
        """
        Analyze forecast accuracy degradation over time.

        Shows if models become less accurate as vintages progress
        (e.g., regime changes, non-stationarity).

        Args:
            metric: Metric to analyze (default "rmse")

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - vintage_date: Vintage date
            - metric_value: Metric value for this vintage
            - drift_from_start: Change from first vintage
            - drift_pct: Percentage change from first vintage (+/-inf when
              the first vintage's value is 0 and a later one is not; NaN when
              either value is missing)

        Example:
            >>> drift = results.analyze_vintage_drift("rmse")
            >>> print(drift[drift["wflow_id"] == "prep_1_linear_reg_1"])
            vintage_date  rmse  drift_from_start  drift_pct
            2023-01-01    4.5   0.0               0.0%
            2023-04-01    4.8   0.3               6.7%
            2023-07-01    5.2   0.7               15.6%
        """
        # Collect per-vintage metrics
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)

        # Filter to requested metric
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        if len(metric_data) == 0:
            raise ValueError(
                f"Metric '{metric}' not found in results. "
                f"Available metrics: {metrics_df['metric'].unique()}"
            )

        # Calculate drift per workflow
        drift_results = []

        for wflow_id in metric_data["wflow_id"].unique():
            wf_data = metric_data[metric_data["wflow_id"] == wflow_id].sort_values("vintage_date")

            # Get first vintage value as baseline
            first_value = wf_data.iloc[0]["value"]

            # Calculate drift
            wf_data = wf_data.copy()
            wf_data["metric_value"] = wf_data["value"]
            wf_data["drift_from_start"] = wf_data["value"] - first_value
            # Zero-baseline aware (same handling as _degradation_pct), not a hard 0.
            wf_data["drift_pct"] = wf_data["value"].apply(
                lambda v: _degradation_pct(first_value, v)
            )

            drift_results.append(
                wf_data[
                    ["wflow_id", "vintage_date", "metric_value", "drift_from_start", "drift_pct"]
                ]
            )

        result = pd.concat(drift_results, ignore_index=True)
        return result

    def analyze_forecast_horizon(self, metric: str = "rmse") -> pd.DataFrame:
        """
        Analyze performance by fold-level forecast lead time.

        Groups per-fold metrics by the fold's ``forecast_horizon`` (the lead
        time between the end of training and the start of the test window).
        This is a coarse, fold-level view: the lead time is nearly constant
        within one CV design, so month-length differences can show up as
        separate "horizons" (for example 30 and 31 days). To see accuracy at
        each step ahead (1M, 2M, ...), use ``collect_predictions_by_horizon()``
        and ``compute_horizon_metrics()``.

        Args:
            metric: Metric to analyze (default "rmse")

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - horizon: Fold lead time (Timedelta)
            - <metric>: Mean of the requested metric, in a column named after
              it (for example ``rmse``)
            - n_folds: Number of folds with this lead time

        Example:
            >>> horizon_perf = results.analyze_forecast_horizon("rmse")
            >>> print(horizon_perf)
            wflow_id              horizon         rmse   n_folds
            prep_1_linear_reg_1   7 days          4.2    12
            prep_1_linear_reg_1   14 days         4.8    12
        """
        # Collect metrics with horizon info
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)

        # Filter to requested metric
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        if len(metric_data) == 0:
            raise ValueError(
                f"Metric '{metric}' not found in results. "
                f"Available metrics: {metrics_df['metric'].unique()}"
            )

        # Group by workflow and horizon
        horizon_summary = (
            metric_data.groupby(["wflow_id", "forecast_horizon"])["value"]
            .agg(["mean", "count"])
            .reset_index()
        )

        horizon_summary.rename(columns={"mean": f"{metric}", "count": "n_folds"}, inplace=True)

        horizon_summary.rename(columns={"forecast_horizon": "horizon"}, inplace=True)

        return horizon_summary

    def collect_predictions_by_horizon(
        self, horizon_freq=None, zero_based: Optional[bool] = None
    ) -> pd.DataFrame:
        """
        Collect predictions enriched with relative forecast horizon.

        Adds a `relative_horizon` column to predictions showing how far ahead
        each prediction date is from the vintage date (e.g., "1M ahead",
        "3M ahead"), counted in calendar months.

        Args:
            horizon_freq: Deprecated and ignored. Horizons are always counted
                in calendar months. Passing any value emits a
                ``DeprecationWarning``.
            zero_based: How to label a prediction in the SAME calendar month
                as its vintage (a nowcast, M+0).

                - ``True``: label it ``"0M ahead"`` (recommended).
                - ``False``: legacy labelling -- clamp it to ``"1M ahead"``,
                  which merges nowcasts into the one-month-ahead bucket.
                - ``None`` (default): legacy labelling, plus a
                  ``FutureWarning`` when any same-month prediction is
                  relabelled. Deprecated: the default is planned to become
                  ``True`` in a future minor release.

        Returns:
            DataFrame with columns:
            - wflow_id: Workflow identifier
            - vintage_date: Vintage used for forecast
            - date: Observation date
            - actual: Actual outcome value
            - .pred: Predicted value
            - residual: actual - .pred
            - relative_horizon: Label like "1M ahead", "2M ahead", etc.

        Example:
            >>> preds = results.collect_predictions_by_horizon()
            >>> print(preds[['wflow_id', 'vintage_date', 'date', 'relative_horizon']].head())
            wflow_id              vintage_date  date        relative_horizon
            prep_1_linear_reg_1   2023-01-01    2023-02-01  1M ahead
            prep_1_linear_reg_1   2023-01-01    2023-03-01  2M ahead
        """
        if horizon_freq is not None:
            warnings.warn(
                "horizon_freq is deprecated and ignored: horizons are always "
                "counted in calendar months. Remove the argument.",
                DeprecationWarning,
                stacklevel=2,
            )
        preds = self.collect_predictions()
        if preds.empty:
            return preds

        pred_dates = pd.to_datetime(preds[self.date_col])
        vint_dates = pd.to_datetime(preds["vintage_date"])
        # Calendar month difference
        months_ahead = (
            (pred_dates.dt.year - vint_dates.dt.year) * 12
            + (pred_dates.dt.month - vint_dates.dt.month)
        ).astype(int)
        floor = 0 if zero_based else 1
        if zero_based is None and (months_ahead < 1).any():
            warnings.warn(
                f"{int((months_ahead < 1).sum())} same-month (M+0) predictions "
                "are labelled '1M ahead' (legacy); pass zero_based=True to label "
                "them '0M ahead' or zero_based=False to keep the legacy labels. "
                "The default will change to zero_based=True.",
                FutureWarning,
                stacklevel=2,
            )
        preds["relative_horizon"] = [f"{m}M ahead" for m in months_ahead.clip(lower=floor)]
        preds = preds.sort_values(["wflow_id", "vintage_date", self.date_col]).reset_index(
            drop=True
        )

        return preds

    def compute_horizon_metrics(
        self,
        metrics_list=None,
        zero_based: Optional[bool] = None,
        by_vintage: bool = False,
    ) -> pd.DataFrame:
        """
        Compute evaluation metrics grouped by forecast horizon.

        Calculates metrics for each combination of workflow and relative
        horizon, aggregating across all vintages. This enables analysis of
        how model accuracy varies with forecast distance.

        Args:
            metrics_list: List of metric functions from py_yardstick.
                Each function should accept (truth, estimate) and return
                a DataFrame with 'metric' and 'value' columns.
                Defaults to [rmse, mae, mape].
            zero_based: Same-month (M+0) horizon labelling; see
                :meth:`collect_predictions_by_horizon`.
            by_vintage: If False (default), pool vintages into one row per
                workflow and horizon, and skip a horizon with fewer than 2
                predictions. If True, add ``vintage_date`` and score each
                vintage on its own, including a vintage with one prediction.
                Pooled rows (``by_vintage=False``) are unchanged.

        Returns:
            DataFrame with columns:
            - wflow_id: Workflow identifier
            - vintage_date: Vintage date, only when ``by_vintage`` is True
            - relative_horizon: Label like "1M ahead", "2M ahead", etc.
            - metric: Metric name
            - value: Metric value

        Example:
            >>> horizon_metrics = results.compute_horizon_metrics()
            >>> print(horizon_metrics.head())
            wflow_id              relative_horizon  metric  value
            prep_1_linear_reg_1   1M ahead          rmse    3.2
            prep_1_linear_reg_1   1M ahead          mae     2.8
        """
        if metrics_list is None:
            from py_yardstick import rmse, mae, mape

            metrics_list = [rmse, mae, mape]

        id_cols = ["wflow_id", "relative_horizon"]
        if by_vintage:
            id_cols = ["wflow_id", "vintage_date", "relative_horizon"]
        empty = pd.DataFrame(columns=id_cols + ["metric", "value"])
        min_rows = 1 if by_vintage else 2

        preds = self.collect_predictions_by_horizon(zero_based=zero_based)
        if preds.empty:
            warnings.warn("No predictions found for horizon metrics.", UserWarning)
            return empty

        results = []
        skipped = 0
        grouped = preds.groupby(id_cols)

        for key, group in grouped:
            if not isinstance(key, tuple):
                key = (key,)
            labels = dict(zip(id_cols, key))
            if len(group) < min_rows:
                skipped += 1
                continue

            truth = group["actual"]
            estimate = group[".pred"]

            for metric_fn in metrics_list:
                metric_name = getattr(metric_fn, "__name__", repr(metric_fn))
                try:
                    metric_result = metric_fn(truth, estimate)
                    results.append(
                        {
                            **labels,
                            "metric": metric_result["metric"].iloc[0],
                            "value": metric_result["value"].iloc[0],
                        }
                    )
                except (TypeError, ValueError, KeyError, IndexError) as e:
                    # F-036: don't silently drop metric failures. Surface them so a
                    # genuinely broken metric/data shape is visible rather than the
                    # backtest quietly returning fewer rows. (NameError/AttributeError
                    # are intentionally NOT caught: they indicate a programming bug.)
                    warnings.warn(
                        f"Backtest metric '{metric_name}' failed for wflow_id="
                        f"{labels['wflow_id']!r}, horizon={labels['relative_horizon']!r} "
                        f"and was skipped: {type(e).__name__}: {e}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue

        if len(results) == 0:
            if skipped and not by_vintage:
                warnings.warn(
                    f"No horizon metrics: {skipped} horizon group(s) had fewer than 2 "
                    "predictions and were skipped. Pass by_vintage=True to score each vintage.",
                    UserWarning,
                    stacklevel=2,
                )
            return empty

        return pd.DataFrame(results)[id_cols + ["metric", "value"]]

    def compute_directional_accuracy(
        self,
        reference: pd.DataFrame,
        reference_col: str = "forward_price",
        by: str = "horizon",
        join_on: Optional[List[str]] = None,
        confidence: float = 0.95,
        zero_based: Optional[bool] = True,
    ) -> pd.DataFrame:
        """
        Directional accuracy of backtest predictions against a reference price.

        Hit = ``sign(.pred - ref) == sign(actual - ref)``, where ``ref`` is typically the
        forward price known at the as-of (vintage) date and ``actual`` the settlement.
        Ties (zero sign) and rows without a reference are not scored.

        Args:
            reference: DataFrame with ``vintage_date`` (as-of), ``date`` (target date,
                same convention as the prediction frames) and ``reference_col``; any
                further shared key columns (e.g. ``group``) are added via ``join_on``.
            reference_col: Name of the reference-price column.
            by: ``"horizon"`` (one row per wflow_id x relative_horizon) or ``"asof"``
                (one row per wflow_id x relative_horizon x vintage_date).
            join_on: Join keys; default ``["vintage_date", self.date_col]`` (the
                VintageCV date column, ``"date"`` unless configured) plus ``group``
                when present in both frames.
            confidence: Wilson interval level.
            zero_based: passed to :meth:`collect_predictions_by_horizon`.

        Returns:
            ``wflow_id, relative_horizon, [vintage_date,] n, n_hits, hit_rate,
            ci_lower, ci_upper, n_asof``. ``n_asof`` is the number of distinct as-of
            dates behind the cell (overlapping targets are serially dependent, so
            ``n`` overstates the effective sample).
        """
        if by not in ("horizon", "asof"):
            raise ValueError("by must be 'horizon' or 'asof'")
        preds = self.collect_predictions_by_horizon(zero_based=zero_based)
        cols = (
            ["wflow_id", "relative_horizon"]
            + (["vintage_date"] if by == "asof" else [])
            + ["n", "n_hits", "hit_rate", "ci_lower", "ci_upper", "n_asof"]
        )
        if preds.empty:
            return pd.DataFrame(columns=cols)
        keys = join_on or ["vintage_date", self.date_col] + (
            ["group"] if "group" in preds.columns and "group" in reference.columns else []
        )
        ref = reference[keys + [reference_col]].copy()
        for k in ("vintage_date", self.date_col):
            ref[k] = pd.to_datetime(ref[k])
        p = preds.copy()
        for k in ("vintage_date", self.date_col):
            p[k] = pd.to_datetime(p[k])
        m = p.merge(ref.drop_duplicates(keys), on=keys, how="left")
        sa = np.sign(m["actual"] - m[reference_col])
        sp = np.sign(m[".pred"] - m[reference_col])
        m["_ok"] = sa.notna() & sp.notna() & (sa != 0) & (sp != 0)
        m["_hit"] = m["_ok"] & (sa == sp)
        gkeys = ["wflow_id", "relative_horizon"] + (["vintage_date"] if by == "asof" else [])
        rows = []
        for key, g in m[m["_ok"]].groupby(gkeys):
            key = key if isinstance(key, tuple) else (key,)
            n, k = len(g), int(g["_hit"].sum())
            lo, hi = wilson_interval(k, n, confidence)
            rows.append(
                {
                    **dict(zip(gkeys, key)),
                    "n": n,
                    "n_hits": k,
                    "hit_rate": k / n,
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "n_asof": g["vintage_date"].nunique(),
                }
            )
        return pd.DataFrame(rows, columns=cols)

    def compare_vintage_vs_final(
        self, metric: str = "rmse", final_results: Optional[Any] = None
    ) -> pd.DataFrame:
        """
        Compare backtest (vintage) vs final revised data performance.

        Shows impact of data revisions on model accuracy.
        "How much does data revision affect my forecasts?"

        Args:
            metric: Metric to compare (default "rmse")
            final_results: Results from fitting on final (fully revised) data. Either
                a :class:`BacktestResults`, or the ``WorkflowSetResults`` returned by
                ``WorkflowSet.fit_resamples`` (its raw per-resample metrics are averaged
                per ``wflow_id``; the fold-count check is skipped because resamples are
                not vintages). Any other type raises ``TypeError``.
                If provided, computes actual revision impact comparison.
                If None, returns vintage metrics only with NaN for final metrics.

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - vintage_metric: Performance using vintage data
            - final_metric: Performance using final revised data
            - revision_impact: Difference (final - vintage)
            - revision_impact_pct: Percentage difference
            - is_improvement: Boolean if revision improved forecast (lower metric is better)

        Example:
            >>> # First, fit backtests on vintage data
            >>> vintage_results = wf_set.fit_backtests(vintage_cv, metrics)
            >>>
            >>> # Then fit on final data using regular CV
            >>> final_results = wf_set.fit_resamples(final_cv, metrics)
            >>>
            >>> # Compare revision impact
            >>> comparison = vintage_results.compare_vintage_vs_final(
            ...     metric="rmse",
            ...     final_results=final_results
            ... )
            >>> print(comparison)
            wflow_id              vintage_rmse  final_rmse  revision_impact  is_improvement
            prep_1_linear_reg_1   5.2           4.8         -0.4             True
        """
        # Get vintage metrics (average across folds)
        metrics_df = self.collect_metrics(by_vintage=False, summarize=False)
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        if len(metric_data) == 0:
            raise ValueError(
                f"Metric '{metric}' not found in results. "
                f"Available metrics: {metrics_df['metric'].unique()}"
            )

        result = metric_data[["wflow_id", "value"]].copy()
        result.rename(columns={"value": f"vintage_{metric}"}, inplace=True)

        if final_results is not None:
            if isinstance(final_results, BacktestResults):
                final_wf_ids = set(final_results.results.keys())
                final_folds = {
                    wf_id: len(final_results.results[wf_id].get("folds", []))
                    for wf_id in final_wf_ids
                }
                final_metrics_df = final_results.collect_metrics(by_vintage=False, summarize=False)
            elif _is_workflowset_results(final_results):
                # WorkflowSet.fit_resamples result: one raw metric row per resample
                # (per group for nested fits); average to one value per workflow.
                final_wf_ids = {row["wflow_id"] for row in final_results.results}
                final_folds = {}
                raw = final_results.collect_metrics(summarize=False)
                raw = raw.assign(value=pd.to_numeric(raw["value"], errors="coerce"))
                final_metrics_df = raw.groupby(["wflow_id", "metric"], as_index=False)[
                    "value"
                ].mean()
            else:
                raise TypeError(
                    "final_results must be a BacktestResults or the WorkflowSetResults "
                    f"returned by WorkflowSet.fit_resamples, got {type(final_results).__name__}"
                )

            # Check for workflow ID mismatches
            vintage_wf_ids = set(self.results.keys())
            if vintage_wf_ids != final_wf_ids:
                missing_in_final = vintage_wf_ids - final_wf_ids
                missing_in_vintage = final_wf_ids - vintage_wf_ids
                if missing_in_final or missing_in_vintage:
                    warnings.warn(
                        f"Workflow ID mismatch between vintage and final results. "
                        f"Missing in final: {missing_in_final or 'none'}. "
                        f"Missing in vintage: {missing_in_vintage or 'none'}. "
                        f"Only matching workflows will be compared.",
                        UserWarning,
                    )
            # Check for fold count mismatches
            for wf_id in vintage_wf_ids & final_wf_ids:
                if wf_id not in final_folds:
                    continue
                v_folds = len(self.results[wf_id].get("folds", []))
                f_folds = final_folds[wf_id]
                if v_folds != f_folds:
                    warnings.warn(
                        f"Fold count mismatch for '{wf_id}': vintage has {v_folds} folds, "
                        f"final has {f_folds} folds. Metrics are averaged across different "
                        f"numbers of folds, which may not be a fair comparison.",
                        UserWarning,
                    )
                    break  # Only warn once

            # Get final data metrics
            final_metric_data = final_metrics_df[final_metrics_df["metric"] == metric].copy()

            if len(final_metric_data) == 0:
                raise ValueError(
                    f"Metric '{metric}' not found in final_results. "
                    f"Available metrics: {final_metrics_df['metric'].unique()}"
                )

            # Merge vintage and final metrics
            final_metric_data = final_metric_data[["wflow_id", "value"]].copy()
            final_metric_data.rename(columns={"value": f"final_{metric}"}, inplace=True)

            result = result.merge(final_metric_data, on="wflow_id", how="outer")

            # Compute revision impact
            result["revision_impact"] = result[f"final_{metric}"] - result[f"vintage_{metric}"]
            result["revision_impact_pct"] = (
                result["revision_impact"] / result[f"vintage_{metric}"] * 100
            ).round(2)

            # For metrics like RMSE/MAE where lower is better, improvement means negative impact
            result["is_improvement"] = result["revision_impact"] < 0
        else:
            # No final results provided - return placeholders with warning
            result[f"final_{metric}"] = np.nan
            result["revision_impact"] = np.nan
            result["revision_impact_pct"] = np.nan
            result["is_improvement"] = np.nan

            warnings.warn(
                "compare_vintage_vs_final() requires final_results parameter for actual comparison. "
                "Pass BacktestResults from fitting on final (fully revised) data.\n"
                "Example: vintage_results.compare_vintage_vs_final('rmse', final_results=final_results)",
                UserWarning,
            )

        return result

    def analyze_revision_magnitude(
        self,
        vintage_data: Optional[pd.DataFrame] = None,
        as_of_col: str = "as_of_date",
        date_column: Optional[str] = None,
        value_cols: Optional[List[str]] = None,
        group_col: Optional[Union[str, List[str]]] = None,
        *,
        date_col: Optional[str] = None,
        group_by: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """
        Analyze magnitude of data revisions per observation.

        Requires access to the original vintage data with multiple vintages
        per observation date.

        Args:
            vintage_data: DataFrame with vintage data (multiple as_of_dates per date)
            as_of_col: Name of vintage date column
            date_column: Name of observation date column (default ``"date"``)
            value_cols: List of numeric columns to analyze revisions for.
                If None, analyzes all numeric columns except date columns
                (and except the ``group_col`` columns).
            group_col: Optional panel identifier column(s). Without it, rows that
                share an observation date are treated as vintages of ONE series, so a
                panel collapses to one row per date. With it, revisions are keyed per
                (group, date) and the result gains the group column(s).
            date_col: Deprecated alias for ``date_column``. Emits
                :class:`DeprecationWarning` when used.
            group_by: Deprecated alias for ``group_col``. Emits
                :class:`DeprecationWarning` when used.

        Returns:
            DataFrame with revision statistics per observation:
            - group: group column(s), only when ``group_col`` is given
            - date: Observation date
            - column: Column name
            - first_value: Initial vintage value
            - final_value: Final vintage value
            - revision: final - first
            - revision_pct: (final - first) / |first| * 100
            - n_revisions: Number of distinct vintages for this observation
            - revision_std: Standard deviation across vintages

        Example:
            >>> revision_stats = results.analyze_revision_magnitude(
            ...     vintage_data=vintage_df,
            ...     as_of_col="as_of_date",
            ...     date_column="date"
            ... )
            >>> print(revision_stats[revision_stats["column"] == "sales"])
            date        first_value  final_value  revision  revision_pct  n_revisions
            2023-01-01  100.5        102.3        1.8       1.79%         3
            2023-01-02  98.2         99.1         0.9       0.92%         3
        """
        date_column = _resolve_date_column(
            "analyze_revision_magnitude()", date_column, date_col, required=False
        )
        date_column = date_column if date_column is not None else "date"
        group_col = _resolve_renamed_arg(
            "analyze_revision_magnitude()", "group_col", group_col, "group_by", group_by
        )
        if vintage_data is None:
            raise ValueError(
                "vintage_data parameter required. Pass the original vintage DataFrame "
                "with multiple as_of_dates per observation date."
            )

        # Validate columns exist
        if as_of_col not in vintage_data.columns:
            raise ValueError(f"as_of_col '{as_of_col}' not found in vintage_data")
        if date_column not in vintage_data.columns:
            raise ValueError(f"date_column '{date_column}' not found in vintage_data")
        gcols = _group_cols(group_col)
        missing = [c for c in gcols if c not in vintage_data.columns]
        if missing:
            raise ValueError(f"group_col column(s) {missing} not found in vintage_data")

        # Determine value columns
        if value_cols is None:
            # Use all numeric columns except date columns
            value_cols = [
                col
                for col in vintage_data.columns
                if pd.api.types.is_numeric_dtype(vintage_data[col])
                and col not in [as_of_col, date_column, *gcols]
            ]

        if len(value_cols) == 0:
            raise ValueError("No numeric value columns found to analyze")

        revision_stats = []

        for col in value_cols:
            # Group by observation date
            for key, group in vintage_data.groupby(gcols + [date_column]):
                key = key if isinstance(key, tuple) else (key,)
                obs_date = key[-1]
                # Sort by vintage date
                group = group.sort_values(as_of_col)

                # Get first and final values
                first_value = group[col].iloc[0]
                final_value = group[col].iloc[-1]
                n_revisions = len(group)

                # Calculate revision
                revision = final_value - first_value
                revision_pct = (revision / abs(first_value) * 100) if first_value != 0 else np.nan
                revision_std = group[col].std() if n_revisions > 1 else 0

                revision_stats.append(
                    {
                        **dict(zip(gcols, key[:-1])),
                        "date": obs_date,
                        "column": col,
                        "first_value": first_value,
                        "final_value": final_value,
                        "revision": revision,
                        "revision_pct": (
                            round(revision_pct, 2) if pd.notna(revision_pct) else np.nan
                        ),
                        "n_revisions": n_revisions,
                        "revision_std": round(revision_std, 4),
                    }
                )

        result = pd.DataFrame(revision_stats)
        return result.sort_values(["column", *gcols, "date"]).reset_index(drop=True)

    def detect_revision_outliers(
        self,
        vintage_data: pd.DataFrame,
        as_of_col: str = "as_of_date",
        date_column: Optional[str] = None,
        value_cols: Optional[List[str]] = None,
        threshold: float = 3.0,
        method: str = "zscore",
        group_col: Optional[Union[str, List[str]]] = None,
        *,
        date_col: Optional[str] = None,
        group_by: Optional[Union[str, List[str]]] = None,
    ) -> pd.DataFrame:
        """
        Detect observations with unusually large revisions.

        Identifies data points where revisions are statistical outliers,
        which may indicate data quality issues or unusual events.

        Args:
            vintage_data: DataFrame with vintage data
            as_of_col: Name of vintage date column
            date_column: Name of observation date column (default ``"date"``)
            value_cols: List of numeric columns to analyze
            threshold: Number of standard deviations for outlier detection (default 3.0)
            method: Detection method - "zscore" or "iqr"
            group_col: Optional panel identifier column(s). Revisions are keyed per
                (group, date) and outlier statistics are computed within each
                (group, column), so one series' revision scale never masks another's.
            date_col: Deprecated alias for ``date_column``. Emits
                :class:`DeprecationWarning` when used.
            group_by: Deprecated alias for ``group_col``. Emits
                :class:`DeprecationWarning` when used.

        Returns:
            DataFrame of outlier revisions with:
            - group: group column(s), only when ``group_col`` is given
            - date: Observation date
            - column: Column with outlier revision
            - revision: Revision magnitude
            - revision_pct: Revision percentage
            - zscore: Z-score of revision (if method="zscore")
            - is_outlier: Boolean indicator

        Example:
            >>> outliers = results.detect_revision_outliers(
            ...     vintage_data=vintage_df,
            ...     threshold=2.5
            ... )
            >>> print(outliers[outliers["is_outlier"]])
            date        column  revision  revision_pct  zscore  is_outlier
            2023-03-15  sales   25.3      12.5%         3.2     True
        """
        date_column = _resolve_date_column(
            "detect_revision_outliers()", date_column, date_col, required=False
        )
        group_col = _resolve_renamed_arg(
            "detect_revision_outliers()", "group_col", group_col, "group_by", group_by
        )
        # First get revision magnitudes
        revision_df = self.analyze_revision_magnitude(
            vintage_data=vintage_data,
            as_of_col=as_of_col,
            date_column=date_column,
            value_cols=value_cols,
            group_col=group_col,
        )
        gcols = _group_cols(group_col)

        if len(revision_df) == 0:
            return pd.DataFrame(
                columns=[
                    *gcols,
                    "date",
                    "column",
                    "revision",
                    "revision_pct",
                    "zscore",
                    "is_outlier",
                ]
            )

        result_rows = []

        # Detect outliers within each (column, group) series
        for key, col_data in revision_df.groupby(["column"] + gcols, sort=False):
            key = key if isinstance(key, tuple) else (key,)
            col = key[0]
            gvals = dict(zip(gcols, key[1:]))
            col_data = col_data.copy()
            revisions = col_data["revision"].values

            if method == "zscore":
                # Z-score method
                mean_rev = np.nanmean(revisions)
                std_rev = np.nanstd(revisions)

                if std_rev > 0:
                    zscores = (revisions - mean_rev) / std_rev
                else:
                    zscores = np.zeros_like(revisions)

                is_outlier = np.abs(zscores) > threshold

                for idx, (_, row) in enumerate(col_data.iterrows()):
                    result_rows.append(
                        {
                            **gvals,
                            "date": row["date"],
                            "column": col,
                            "revision": row["revision"],
                            "revision_pct": row["revision_pct"],
                            "zscore": round(zscores[idx], 2),
                            "is_outlier": bool(is_outlier[idx]),
                        }
                    )

            elif method == "iqr":
                # IQR method
                q1 = np.nanpercentile(revisions, 25)
                q3 = np.nanpercentile(revisions, 75)
                iqr = q3 - q1

                lower_bound = q1 - threshold * iqr
                upper_bound = q3 + threshold * iqr

                for _, row in col_data.iterrows():
                    is_out = row["revision"] < lower_bound or row["revision"] > upper_bound
                    result_rows.append(
                        {
                            **gvals,
                            "date": row["date"],
                            "column": col,
                            "revision": row["revision"],
                            "revision_pct": row["revision_pct"],
                            "iqr_bounds": f"[{lower_bound:.2f}, {upper_bound:.2f}]",
                            "is_outlier": bool(is_out),
                        }
                    )
            else:
                raise ValueError(f"Unknown method: '{method}'. Use 'zscore' or 'iqr'.")

        return pd.DataFrame(result_rows)

    def test_model_significance(
        self,
        model_a: str,
        model_b: str,
        metric: str = "rmse",
        alpha: float = 0.05,
        alternative: str = "two-sided",
    ) -> Dict[str, Any]:
        """
        Test if Model A forecasts significantly better than Model B.

        Approximate, fold-level comparison -- NOT a full Diebold-Mariano test.
        It runs a paired t-test (t distribution, n_folds - 1 df) on one loss
        differential per vintage, built from the per-vintage METRIC values
        (``metric_a**2 - metric_b**2`` for squared-error metrics such as rmse,
        i.e. the per-vintage MSE difference; ``|metric_a| - |metric_b|`` for
        mae/mape/smape/mase). It does not use per-prediction losses and
        does not correct for autocorrelation or overlapping horizons (no
        Newey-West variance, no Harvey-Leybourne-Newbold correction), so
        p-values may be anti-conservative. ``dm_statistic`` is this t statistic. For the
        proper DM/HLN test on per-prediction losses use
        :meth:`diebold_mariano_test`.

        Args:
            model_a: Workflow ID for first model
            model_b: Workflow ID for second model
            metric: Metric to compare (default "rmse")
            alpha: Significance level (default 0.05)
            alternative: "two-sided", "less" (A < B), or "greater" (A > B)

        Returns:
            Dictionary with:
            - dm_statistic: Paired t statistic on the per-vintage loss
              differentials (see above; not a HAC-corrected DM statistic)
            - p_value: P-value for the test
            - is_significant: Boolean if result is statistically significant
            - winner: Which model is significantly better (or "tie")
            - interpretation: Human-readable interpretation
            - model_a_mean: Mean metric for model A
            - model_b_mean: Mean metric for model B
            - n_folds: Number of folds used for comparison

        Example:
            >>> result = results.test_model_significance(
            ...     model_a="prep_1_rand_forest_1",
            ...     model_b="prep_1_linear_reg_1",
            ...     metric="rmse"
            ... )
            >>> print(result["interpretation"])
            'Model prep_1_rand_forest_1 is significantly better (p=0.023)'

        References:
            Diebold, F.X. and Mariano, R.S. (1995). Comparing Predictive Accuracy.
            Journal of Business & Economic Statistics, 13(3), 253-263.
        """
        # Collect per-vintage metrics
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)
        metric_data = metrics_df[metrics_df["metric"] == metric]

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")

        # Get metrics for both models
        model_a_data = metric_data[metric_data["wflow_id"] == model_a].sort_values("vintage_date")
        model_b_data = metric_data[metric_data["wflow_id"] == model_b].sort_values("vintage_date")

        if len(model_a_data) == 0:
            raise ValueError(f"Model '{model_a}' not found in results")
        if len(model_b_data) == 0:
            raise ValueError(f"Model '{model_b}' not found in results")

        # Align by vintage date
        merged = model_a_data[["vintage_date", "value"]].merge(
            model_b_data[["vintage_date", "value"]], on="vintage_date", suffixes=("_a", "_b")
        )

        if len(merged) < 2:
            raise ValueError(
                f"Need at least 2 matching vintages to compare models. "
                f"Found {len(merged)} matching vintages."
            )

        errors_a = merged["value_a"].values
        errors_b = merged["value_b"].values
        n = len(errors_a)

        # Compute loss differential (for RMSE/MAE, lower is better)
        # d_t = L(e_a,t) - L(e_b,t) where L depends on the metric
        # Use appropriate loss function based on metric
        if metric.lower() in ("mae", "mape", "smape", "mase"):
            # For absolute-error metrics, use absolute loss
            loss_diff = np.abs(errors_a) - np.abs(errors_b)
        else:
            # For squared-error metrics (rmse, mse), use squared loss
            loss_diff = errors_a**2 - errors_b**2

        # Diebold-Mariano test statistic
        mean_diff = np.mean(loss_diff)
        var_diff = np.var(loss_diff, ddof=1)

        dm_stat = mean_diff / np.sqrt(var_diff / n)

        # P-value based on alternative hypothesis
        if alternative == "two-sided":
            p_value = 2 * (1 - stats.t.cdf(abs(dm_stat), df=n - 1))
        elif alternative == "less":  # H1: A < B (A is better for error metrics)
            p_value = stats.t.cdf(dm_stat, df=n - 1)
        elif alternative == "greater":  # H1: A > B (B is better)
            p_value = 1 - stats.t.cdf(dm_stat, df=n - 1)
        else:
            raise ValueError(f"alternative must be 'two-sided', 'less', or 'greater'")

        # Determine winner
        is_significant = p_value < alpha
        model_a_mean = errors_a.mean()
        model_b_mean = errors_b.mean()

        if is_significant:
            if dm_stat < 0:  # Model A has lower squared errors
                winner = model_a
                interpretation = f"Model {model_a} is significantly better (p={p_value:.4f})"
            else:
                winner = model_b
                interpretation = f"Model {model_b} is significantly better (p={p_value:.4f})"
        else:
            winner = "tie"
            interpretation = f"No significant difference between models (p={p_value:.4f})"

        return {
            "dm_statistic": round(dm_stat, 4),
            "p_value": round(p_value, 4),
            "is_significant": is_significant,
            "winner": winner,
            "interpretation": interpretation,
            "model_a_mean": round(model_a_mean, 4),
            "model_b_mean": round(model_b_mean, 4),
            "n_folds": n,
            "alpha": alpha,
            "alternative": alternative,
        }

    def diebold_mariano_test(
        self,
        model_a: str,
        model_b: str,
        h: Optional[int] = None,
        loss: str = "squared",
        alternative: str = "two-sided",
        alpha: float = 0.05,
        hln: bool = True,
        by: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Diebold-Mariano test (with Harvey-Leybourne-Newbold correction) on
        per-prediction losses.

        Model predictions are paired on (``vintage_date``, ``date``) plus any
        ``by`` columns, and ordered by ``date`` then ``vintage_date``. For each
        pair the loss differential is ``d_t = L(e_a,t) - L(e_b,t)`` with
        ``e = actual - .pred``. The long-run variance of ``d_bar`` uses a
        Newey-West (Bartlett-kernel) estimator with ``h - 1`` lags::

            gamma_k = (1/T) * sum_{t>k} (d_t - d_bar)(d_{t-k} - d_bar)
            V       = (gamma_0 + 2 * sum_{k=1}^{h-1} (1 - k/h) * gamma_k) / T
            DM      = d_bar / sqrt(V)

        With ``hln=True`` (default) the statistic is multiplied by the HLN
        small-sample factor ``sqrt((T + 1 - 2h + h(h-1)/T) / T)`` and compared
        with a t distribution on ``T - 1`` df; with ``hln=False`` the raw DM
        statistic is compared with the standard normal.

        Args:
            model_a: Workflow ID of the first model.
            model_b: Workflow ID of the second model.
            h: Forecast horizon in steps (sets the Newey-West lag ``h - 1``).
                ``None`` (default) uses the largest number of predictions any
                single vintage made for either model -- a conservative choice
                when each vintage forecasts several overlapping steps. Pass
                ``h=1`` for one-step-ahead forecasts.
            loss: ``"squared"`` (default) or ``"absolute"``.
            alternative: ``"two-sided"``, ``"less"`` (H1: A has lower loss,
                i.e. A is more accurate) or ``"greater"`` (H1: B is more
                accurate).
            alpha: Significance level.
            hln: Apply the Harvey-Leybourne-Newbold (1997) correction.
            by: Extra key columns (e.g. a panel/group column) used to pair
                the two models' predictions.

        Returns:
            Dictionary with ``statistic`` (DM or HLN-corrected),
            ``dm_statistic`` (uncorrected), ``p_value``, ``is_significant``,
            ``winner`` (``model_a``, ``model_b`` or ``"tie"``),
            ``interpretation``, ``mean_loss_diff``, ``model_a_mean_loss``,
            ``model_b_mean_loss``, ``n_obs``, ``h``, ``nw_lags``, ``loss``,
            ``hln``, ``alpha``, ``alternative``.

        References:
            Diebold, F.X. and Mariano, R.S. (1995). Comparing Predictive
            Accuracy. Journal of Business & Economic Statistics, 13(3), 253-263.
            Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the
            equality of prediction mean squared errors. International Journal
            of Forecasting, 13(2), 281-291.
        """
        if loss not in ("squared", "absolute"):
            raise ValueError(f"loss must be 'squared' or 'absolute', got {loss!r}")
        if alternative not in ("two-sided", "less", "greater"):
            raise ValueError("alternative must be 'two-sided', 'less', or 'greater'")

        preds = self.collect_predictions()
        if preds.empty:
            raise ValueError("No predictions found in results")
        keys = ["vintage_date", self.date_col] + list(by or [])
        missing = [c for c in keys + ["actual", ".pred"] if c not in preds.columns]
        if missing:
            raise ValueError(f"Predictions are missing columns: {missing}")

        frames = {}
        for name in (model_a, model_b):
            sub = preds[preds["wflow_id"] == name]
            if sub.empty:
                raise ValueError(f"Model '{name}' not found in results")
            if sub.duplicated(keys).any():
                raise ValueError(
                    f"Model '{name}' has duplicate predictions per {keys}; "
                    "pass the panel/group column(s) via by="
                )
            frames[name] = sub[keys + ["actual", ".pred"]]

        merged = frames[model_a].merge(frames[model_b], on=keys, suffixes=("_a", "_b"))
        merged = merged.dropna(subset=["actual_a", ".pred_a", "actual_b", ".pred_b"])
        merged = merged.sort_values([self.date_col, "vintage_date"] + list(by or []))
        T = len(merged)
        if T < 2:
            raise ValueError(f"Need at least 2 paired predictions, found {T}")

        e_a = (merged["actual_a"] - merged[".pred_a"]).to_numpy(dtype=float)
        e_b = (merged["actual_b"] - merged[".pred_b"]).to_numpy(dtype=float)
        if loss == "squared":
            l_a, l_b = e_a**2, e_b**2
        else:
            l_a, l_b = np.abs(e_a), np.abs(e_b)
        d = l_a - l_b

        if h is None:
            group_keys = ["vintage_date"] + list(by or [])
            h = max(
                int(frames[name].groupby(group_keys).size().max()) for name in (model_a, model_b)
            )
            h = max(h, 1)
        h = int(h)
        if h < 1:
            raise ValueError(f"h must be >= 1, got {h}")
        if h >= T:
            raise ValueError(f"h ({h}) must be smaller than the number of paired predictions ({T})")

        d_bar = d.mean()
        dc = d - d_bar
        lr_var = np.dot(dc, dc) / T
        for k in range(1, h):
            lr_var += 2.0 * (1.0 - k / h) * np.dot(dc[k:], dc[:-k]) / T
        var_dbar = lr_var / T
        if not np.isfinite(var_dbar) or var_dbar <= 0:
            raise ValueError("Loss differential has zero variance; DM statistic undefined")

        dm_stat = d_bar / np.sqrt(var_dbar)
        if hln:
            factor = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
            stat = dm_stat * factor
            dist = stats.t(df=T - 1)
        else:
            stat = dm_stat
            dist = stats.norm()

        if alternative == "two-sided":
            p_value = 2 * dist.sf(abs(stat))
        elif alternative == "less":
            p_value = dist.cdf(stat)
        else:
            p_value = dist.sf(stat)

        is_significant = bool(p_value < alpha)
        if is_significant:
            winner = model_a if stat < 0 else model_b
            interpretation = f"Model {winner} is significantly more accurate (p={p_value:.4f})"
        else:
            winner = "tie"
            interpretation = f"No significant difference between models (p={p_value:.4f})"

        return {
            "statistic": float(stat),
            "dm_statistic": float(dm_stat),
            "p_value": float(p_value),
            "is_significant": is_significant,
            "winner": winner,
            "interpretation": interpretation,
            "mean_loss_diff": float(d_bar),
            "model_a_mean_loss": float(l_a.mean()),
            "model_b_mean_loss": float(l_b.mean()),
            "n_obs": T,
            "h": h,
            "nw_lags": h - 1,
            "loss": loss,
            "hln": hln,
            "alpha": alpha,
            "alternative": alternative,
        }

    def compute_confidence_intervals(
        self, metric: str = "rmse", confidence: float = 0.95, method: str = "t"
    ) -> pd.DataFrame:
        """
        Compute confidence intervals for metrics across vintages.

        Args:
            metric: Metric to compute intervals for
            confidence: Confidence level (default 0.95 for 95% CI)
            method: "t" for t-distribution (small samples) or "normal" for normal

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - mean: Mean metric value
            - std: Standard deviation
            - ci_lower: Lower confidence bound
            - ci_upper: Upper confidence bound
            - n_vintages: Number of vintages

        Example:
            >>> ci = results.compute_confidence_intervals("rmse", confidence=0.95)
            >>> print(ci)
            wflow_id              mean   std    ci_lower  ci_upper  n_vintages
            prep_1_linear_reg_1   5.2    0.3    4.95      5.45      12
        """
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)
        metric_data = metrics_df[metrics_df["metric"] == metric]

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")

        results = []

        for wflow_id in metric_data["wflow_id"].unique():
            wf_data = metric_data[metric_data["wflow_id"] == wflow_id]["value"]
            n = len(wf_data)
            mean = wf_data.mean()
            std = wf_data.std(ddof=1)
            se = std / np.sqrt(n)

            if method == "t":
                # t-distribution (better for small samples)
                t_crit = stats.t.ppf((1 + confidence) / 2, df=n - 1)
                margin = t_crit * se
            elif method == "normal":
                # Normal distribution
                z_crit = stats.norm.ppf((1 + confidence) / 2)
                margin = z_crit * se
            else:
                raise ValueError(f"method must be 't' or 'normal', got '{method}'")

            results.append(
                {
                    "wflow_id": wflow_id,
                    "mean": round(mean, 4),
                    "std": round(std, 4),
                    "ci_lower": round(mean - margin, 4),
                    "ci_upper": round(mean + margin, 4),
                    "n_vintages": n,
                    "confidence": confidence,
                }
            )

        return pd.DataFrame(results)

    def detect_performance_degradation(
        self,
        metric: str = "rmse",
        threshold_pct: float = 10.0,
        window: int = 3,
        maximize: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Detect if recent models are performing worse than historical average.

        Useful for production monitoring to identify when model performance
        is degrading and retraining may be needed.

        Args:
            metric: Metric to monitor (default "rmse")
            threshold_pct: Percentage degradation threshold (default 10%)
            window: Number of recent vintages to compare (default 3)
            maximize: True if higher is better (degradation is a fall), False if
                lower is better (degradation is a rise), None (default) to infer
                from the metric name. An explicit bool wins.

        Returns:
            Dictionary with:
            - has_degradation: Boolean if significant degradation detected
            - degradation_pct: Overall degradation percentage (positive when
              performance worsened, in either direction). ``None`` when no
              workflow has ``window + 1`` vintages, which is too few to compare.
              That case used to return ``0``.
            - recent_avg: Average metric over recent window
            - historical_avg: Average metric over all vintages
            - affected_workflows: List of workflows with degradation
            - trend: "improving", "stable", or "degrading"
            - details: Per-workflow degradation analysis

        Example:
            >>> monitor = results.detect_performance_degradation("rmse", threshold_pct=10)
            >>> if monitor["has_degradation"]:
            ...     print(f"Alert: {len(monitor['affected_workflows'])} workflows degrading")
            ...     print(f"Degradation: {monitor['degradation_pct']:.1f}%")
        """
        metrics_df = self.collect_metrics(by_vintage=True, summarize=False)
        metric_data = metrics_df[metrics_df["metric"] == metric]

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")
        maximize = _maximize_for(metric, maximize)
        worse_sign = -1.0 if maximize else 1.0  # slope sign that means "getting worse"

        workflow_details = []
        affected_workflows = []

        for wflow_id in metric_data["wflow_id"].unique():
            wf_data = metric_data[metric_data["wflow_id"] == wflow_id].sort_values("vintage_date")
            values = wf_data["value"].values

            if len(values) < window + 1:
                # Not enough data for comparison
                continue

            # Split into historical and recent
            historical = values[:-window]
            recent = values[-window:]

            hist_avg = np.mean(historical)
            recent_avg = np.mean(recent)

            # Positive when performance worsened (a rise for error metrics, a fall
            # for score metrics)
            degradation_pct = _worsening_pct(hist_avg, recent_avg, maximize)

            # Determine trend using linear regression
            x = np.arange(len(values))
            slope, _, r_value, p_value, _ = stats.linregress(x, values)

            if worse_sign * slope > 0 and p_value < 0.1:  # Moving the worse way = degrading
                trend = "degrading"
            elif worse_sign * slope < 0 and p_value < 0.1:  # Moving the better way = improving
                trend = "improving"
            else:
                trend = "stable"

            is_degraded = degradation_pct > threshold_pct

            detail = {
                "wflow_id": wflow_id,
                "historical_avg": round(hist_avg, 4),
                "recent_avg": round(recent_avg, 4),
                "degradation_pct": round(degradation_pct, 2),
                "is_degraded": is_degraded,
                "trend": trend,
                "trend_slope": round(slope, 6),
                "trend_p_value": round(p_value, 4),
            }

            workflow_details.append(detail)

            if is_degraded:
                affected_workflows.append(wflow_id)

        # Overall summary
        if len(workflow_details) > 0:
            overall_hist = np.mean([d["historical_avg"] for d in workflow_details])
            overall_recent = np.mean([d["recent_avg"] for d in workflow_details])
            overall_degradation = _worsening_pct(overall_hist, overall_recent, maximize)

            # Overall trend
            degrading_count = sum(1 for d in workflow_details if d["trend"] == "degrading")
            improving_count = sum(1 for d in workflow_details if d["trend"] == "improving")

            if degrading_count > improving_count:
                overall_trend = "degrading"
            elif improving_count > degrading_count:
                overall_trend = "improving"
            else:
                overall_trend = "stable"
        else:
            overall_hist = np.nan
            overall_recent = np.nan
            overall_degradation = None
            overall_trend = "unknown"

        return {
            "has_degradation": len(affected_workflows) > 0,
            "degradation_pct": (
                None if overall_degradation is None else round(overall_degradation, 2)
            ),
            "recent_avg": round(overall_recent, 4) if pd.notna(overall_recent) else None,
            "historical_avg": round(overall_hist, 4) if pd.notna(overall_hist) else None,
            "affected_workflows": affected_workflows,
            "n_affected": len(affected_workflows),
            "n_total": len(workflow_details),
            "trend": overall_trend,
            "threshold_pct": threshold_pct,
            "window": window,
            "details": workflow_details,
        }

    def analyze_coverage(self, alpha: float = 0.05) -> pd.DataFrame:
        """
        Analyze prediction interval coverage if conformal predictions are available.

        Checks if prediction intervals have correct coverage (actuals fall
        within intervals at expected rate).

        Args:
            alpha: Nominal coverage level (1 - alpha). Default 0.05 for 95% intervals.

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - expected_coverage: Expected coverage (1 - alpha)
            - actual_coverage: Observed coverage rate
            - n_predictions: Number of predictions analyzed
            - is_valid: Boolean if actual ≈ expected (within tolerance)

        Example:
            >>> coverage = results.analyze_coverage(alpha=0.05)
            >>> print(coverage[~coverage["is_valid"]])  # Show invalid intervals
        """
        all_predictions = self.collect_predictions()

        if len(all_predictions) == 0:
            return pd.DataFrame(
                columns=[
                    "wflow_id",
                    "expected_coverage",
                    "actual_coverage",
                    "n_predictions",
                    "is_valid",
                ]
            )

        # Check for prediction interval columns
        has_intervals = (
            ".pred_lower" in all_predictions.columns and ".pred_upper" in all_predictions.columns
        )

        if not has_intervals:
            warnings.warn(
                "No prediction intervals found (.pred_lower, .pred_upper columns). "
                "Fit models with conformal_predict() to enable coverage analysis."
            )
            return pd.DataFrame(
                columns=[
                    "wflow_id",
                    "expected_coverage",
                    "actual_coverage",
                    "n_predictions",
                    "is_valid",
                ]
            )

        expected_coverage = 1 - alpha
        tolerance = 0.05  # Allow 5% deviation from expected coverage

        results = []

        for wflow_id in all_predictions["wflow_id"].unique():
            wf_preds = all_predictions[all_predictions["wflow_id"] == wflow_id]

            # Find actual column
            actual_col = None
            for col in ["actual", ".outcome", "y"]:
                if col in wf_preds.columns:
                    actual_col = col
                    break

            if actual_col is None:
                continue

            # Score only rows with a usable actual and interval. NaN compares
            # False against both bounds and would otherwise count as a miss.
            scorable = wf_preds[[actual_col, ".pred_lower", ".pred_upper"]].notna().all(axis=1)
            n_dropped = int((~scorable).sum())
            if n_dropped:
                warnings.warn(
                    f"analyze_coverage: {wflow_id!r} dropped {n_dropped} of {len(wf_preds)} "
                    f"rows with a missing actual or interval bound; n_predictions counts "
                    f"scorable rows only.",
                    UserWarning,
                    stacklevel=2,
                )
            wf_preds = wf_preds[scorable]

            # Calculate coverage
            in_interval = (wf_preds[actual_col] >= wf_preds[".pred_lower"]) & (
                wf_preds[actual_col] <= wf_preds[".pred_upper"]
            )
            n_predictions = len(wf_preds)
            # Plain float: with nullable dtypes (e.g. Float64) an empty boolean
            # Series' mean() is pd.NA, which round() cannot handle.
            actual_coverage = float(in_interval.astype(bool).mean()) if n_predictions else np.nan

            # Check if valid (within tolerance)
            is_valid = bool(n_predictions and abs(actual_coverage - expected_coverage) <= tolerance)

            results.append(
                {
                    "wflow_id": wflow_id,
                    "expected_coverage": expected_coverage,
                    "actual_coverage": round(actual_coverage, 4),
                    "n_predictions": n_predictions,
                    "coverage_gap": round(actual_coverage - expected_coverage, 4),
                    "is_valid": is_valid,
                }
            )

        return pd.DataFrame(results)

    def collect_predictions(self, vintage_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """
        Collect predictions from all workflows and vintages.

        Args:
            vintage_date: If provided, only return predictions for this vintage

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - vintage_date: Vintage used for forecast
            - date: Observation date
            - actual: Actual outcome value
            - .pred: Predicted value
            - residual: actual - .pred

        Example:
            >>> preds = results.collect_predictions()
            >>> preds_jan = results.collect_predictions(vintage_date=pd.Timestamp("2023-01-01"))
        """
        all_predictions = []

        for wflow_id, wf_results in self.results.items():
            folds = wf_results["folds"]

            for fold in folds:
                if "predictions" not in fold:
                    continue

                preds = fold["predictions"].copy()
                vintage_info = fold["vintage_info"]

                # Add metadata
                preds["wflow_id"] = wflow_id
                preds["vintage_date"] = vintage_info["vintage_date"]

                # Filter by vintage if requested
                if vintage_date is not None:
                    if vintage_info["vintage_date"] != vintage_date:
                        continue

                all_predictions.append(preds)

        if len(all_predictions) == 0:
            warnings.warn("No predictions found in results.", UserWarning)
            return pd.DataFrame()

        result = pd.concat(all_predictions, ignore_index=True)
        return result

    def plot_accuracy_over_time(
        self,
        metric: str = "rmse",
        by_workflow: bool = True,
        workflows: Optional[List[str]] = None,
        show: bool = False,
        figsize: Optional[tuple] = None,
        **kwargs,
    ):
        """
        Plot metric performance over time/vintages.

        Delegates to plot_accuracy_over_time() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            by_workflow: If True, separate lines per workflow; if False, aggregate
            workflows: List of workflow IDs to plot (default None = all workflows)
            show: Whether to display plot immediately
            figsize: Optional (width, height) in inches, converted to a plotly
                layout size at 100 px per inch. Default None keeps the plotly
                default width and the ``height`` of the plotting function.
            **kwargs: Additional arguments passed to the plotting function (for example ``height``, ``theme``)

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_accuracy_over_time(metric="rmse", by_workflow=True)
            >>> fig.write_image("accuracy_over_time.png")
        """
        from py_backtest.visualizations.backtest_plots import plot_accuracy_over_time

        fig = plot_accuracy_over_time(
            self,
            metric=metric,
            by_workflow=by_workflow,
            workflows=workflows,
            show=False,
            **kwargs,
        )
        return _finish_figure(fig, figsize, show)

    def plot_horizon_comparison(
        self,
        metric: str = "rmse",
        workflows: Optional[List[str]] = None,
        show: bool = False,
        figsize: Optional[tuple] = None,
        **kwargs,
    ):
        """
        Plot forecast horizon degradation.

        Delegates to plot_horizon_comparison() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            workflows: List of workflow IDs to plot (default None = all workflows)
            show: Whether to display plot immediately
            figsize: Optional (width, height) in inches, converted to a plotly
                layout size at 100 px per inch. Default None keeps the plotly
                default width and the ``height`` of the plotting function.
            **kwargs: Additional arguments passed to the plotting function (for example ``height``, ``theme``)

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_horizon_comparison(metric="rmse")
            >>> fig.write_image("horizon_comparison.png")
        """
        from py_backtest.visualizations.backtest_plots import plot_horizon_comparison

        fig = plot_horizon_comparison(
            self, metric=metric, workflows=workflows, show=False, **kwargs
        )
        return _finish_figure(fig, figsize, show)

    def plot_vintage_drift(
        self,
        metric: str = "rmse",
        workflows: Optional[List[str]] = None,
        show: bool = False,
        figsize: Optional[tuple] = None,
        **kwargs,
    ):
        """
        Plot vintage drift analysis.

        Delegates to plot_vintage_drift() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            workflows: List of workflow IDs to plot (default None = all workflows)
            show: Whether to display plot immediately
            figsize: Optional (width, height) in inches, converted to a plotly
                layout size at 100 px per inch. Default None keeps the plotly
                default width and the ``height`` of the plotting function.
            **kwargs: Additional arguments passed to the plotting function (for example ``height``, ``theme``)

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_vintage_drift(metric="rmse")
            >>> fig.write_image("vintage_drift.png")
        """
        from py_backtest.visualizations.backtest_plots import plot_vintage_drift

        fig = plot_vintage_drift(self, metric=metric, workflows=workflows, show=False, **kwargs)
        return _finish_figure(fig, figsize, show)

    def plot_revision_impact(
        self,
        metric: str = "rmse",
        workflows: Optional[List[str]] = None,
        vintage_vs_final_data: Optional[pd.DataFrame] = None,
        show: bool = False,
        figsize: Optional[tuple] = None,
        **kwargs,
    ):
        """
        Plot data revision impact on predictions.

        Delegates to plot_revision_impact() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            workflows: List of workflow IDs to plot (default None = all workflows)
            vintage_vs_final_data: Optional DataFrame with vintage vs final metrics
            show: Whether to display plot immediately
            figsize: Optional (width, height) in inches, converted to a plotly
                layout size at 100 px per inch. Default None keeps the plotly
                default width and the ``height`` of the plotting function.
            **kwargs: Additional arguments passed to the plotting function (for example ``height``, ``theme``)

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_revision_impact(metric="rmse")
            >>> fig.write_image("revision_impact.png")
        """
        from py_backtest.visualizations.backtest_plots import plot_revision_impact

        fig = plot_revision_impact(
            self,
            metric=metric,
            workflows=workflows,
            vintage_vs_final_data=vintage_vs_final_data,
            show=False,
            **kwargs,
        )
        return _finish_figure(fig, figsize, show)

    def plot_horizon_error_timeline(
        self, metric="rmse", workflow=None, show=False, height=500, theme="emerald_dark", **kwargs
    ):
        """
        Plot error metric over time for each forecast horizon.

        Delegates to plot_horizon_error_timeline() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            workflow: Workflow ID to plot. If None, uses the first workflow found.
            show: Whether to display plot immediately
            height: Plot height in pixels
            theme: Theme name for styling (default 'emerald_dark')
            **kwargs: Additional arguments

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_horizon_error_timeline(metric="rmse")
        """
        from py_backtest.visualizations.backtest_plots import plot_horizon_error_timeline

        return plot_horizon_error_timeline(
            self, metric=metric, workflow=workflow, show=show, height=height, theme=theme, **kwargs
        )

    def plot_horizon_model_comparison(
        self,
        metric="rmse",
        workflows=None,
        show=False,
        height=500,
        theme="emerald_dark",
        plot_type="bar",
        **kwargs,
    ):
        """
        Compare models across forecast horizons.

        Delegates to plot_horizon_model_comparison() function from py_backtest.visualizations.

        Args:
            metric: Which metric to plot (rmse, mae, etc.)
            workflows: List of workflow IDs to compare. If None, uses all workflows.
            show: Whether to display plot immediately
            height: Plot height in pixels
            theme: Theme name for styling (default 'emerald_dark')
            plot_type: "bar" for grouped bars with error bars, "box" for box plots
            **kwargs: Additional arguments

        Returns:
            plotly.graph_objects.Figure

        Example:
            >>> results = wf_set.fit_backtests(vintage_cv, metrics)
            >>> fig = results.plot_horizon_model_comparison(metric="rmse", plot_type="bar")
        """
        from py_backtest.visualizations.backtest_plots import plot_horizon_model_comparison

        return plot_horizon_model_comparison(
            self,
            metric=metric,
            workflows=workflows,
            show=show,
            height=height,
            theme=theme,
            plot_type=plot_type,
            **kwargs,
        )

    def __repr__(self):
        """String representation"""
        n_workflows = len(self.workflow_ids)
        n_vintages = len(self.results[self.workflow_ids[0]]["folds"]) if n_workflows > 0 else 0
        return f"BacktestResults({n_workflows} workflows, {n_vintages} vintages)"
