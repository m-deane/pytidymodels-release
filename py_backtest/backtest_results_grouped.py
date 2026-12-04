"""
Grouped backtest results for panel/hierarchical time series.

Provides BacktestResultsGrouped class for analyzing backtest performance
across multiple groups (regions, products, etc.) with group-specific analysis.
"""

from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from scipy import stats

from py_backtest.backtest_results import BacktestResults, _check_rank_type, _maximize_for
from py_backtest.vintage_utils import _resolve_date_column


class BacktestResultsGrouped:
    """
    Results from backtesting workflows across multiple groups.

    Extends BacktestResults with group-aware analysis methods for
    panel/hierarchical time series forecasting.

    Attributes:
        results: Dictionary mapping (workflow_id, group) to fold results
        workflow_ids: List of workflow IDs
        groups: List of unique groups
        group_col: Name of the group column

    Methods:
        collect_metrics: Collect metrics across groups and vintages
        tidy: Long per-vintage metric frame (broom-style)
        glance: One row per (group, workflow) pair (fold and error counts)
        rank_results: Rank workflows by performance (overall or by group;
            ``type="wide"`` or ``"long"``)
        compare_groups: Compare performance across groups
        identify_problem_groups: Find groups with worst performance
        analyze_group_stability: Analyze consistency across groups
        get_group_results: Get BacktestResults for a specific group
        sensitivity: ``py_sensitivity`` over the stored fold fits (needs
            ``fit_backtests_grouped(..., keep_fits=True)``)

    Example:
        >>> results = wf_set.fit_backtests_grouped(
        ...     vintage_cv,
        ...     metrics,
        ...     group_col="region"
        ... )
        >>> # Compare regions
        >>> group_comparison = results.compare_groups("rmse")
        >>> # Find problem regions
        >>> problems = results.identify_problem_groups("rmse", threshold_percentile=75)
    """

    def __setstate__(self, state):
        # Objects pickled before ``errors`` existed get their own empty dict.
        state.setdefault("errors", {})
        state.setdefault("date_col", "date")
        self.__dict__.update(state)

    def __init__(
        self,
        results: Dict[str, Dict],
        group_col: str,
        groups: List[str],
        errors: Optional[Dict[Tuple[str, Any], str]] = None,
        date_column: Optional[str] = None,
        *,
        date_col: Optional[str] = None,
    ):
        """
        Initialize BacktestResultsGrouped.

        Args:
            results: Dictionary mapping workflow IDs to group results
                Format: {wflow_id: {"groups": {group: {"folds": [...], "metrics": DataFrame}}}}
            group_col: Name of the group column
            groups: List of unique group values
            errors: Optional mapping of (wflow_id, group) to the failure
                message for workflow-group pairs that failed to fit
            date_column: Name of the observation-date column in the stored
                predictions (``VintageCV.date_col``). Defaults to ``"date"``.
            date_col: Deprecated alias for ``date_column``. Emits
                :class:`DeprecationWarning` when used.
        """
        date_column = _resolve_date_column(
            "BacktestResultsGrouped()", date_column, date_col, required=False
        )
        self.date_col = date_column if date_column is not None else "date"
        self.errors = errors or {}
        self.results = results
        self.group_col = group_col
        self.groups = groups
        self.workflow_ids = list(results.keys())

    def collect_metrics(
        self, by_vintage: bool = True, by_group: bool = True, summarize: bool = False
    ) -> pd.DataFrame:
        """
        Collect metrics across groups and vintages.

        Args:
            by_vintage: If True, return per-vintage metrics
            by_group: If True, return per-group metrics
            summarize: If True, compute mean/std across vintages/groups

        Returns:
            DataFrame with columns:
            - wflow_id: Workflow identifier
            - the group column, named whatever ``group_col`` was at construction
              (present when ``by_group`` is True)
            - vintage_date: Vintage date (if by_vintage=True)
            - metric: Metric name
            - value: Metric value

        Example:
            >>> metrics = results.collect_metrics(by_group=True, by_vintage=True)
            >>> print(metrics.head())
        """
        all_metrics = []

        for wflow_id, wf_results in self.results.items():
            for group, group_results in wf_results["groups"].items():
                folds = group_results["folds"]

                for fold in folds:
                    fold_metrics = fold["metrics"]
                    vintage_info = fold["vintage_info"]

                    fold_metrics = fold_metrics.copy()
                    fold_metrics["wflow_id"] = wflow_id
                    fold_metrics[self.group_col] = group
                    fold_metrics["vintage_date"] = vintage_info["vintage_date"]
                    fold_metrics["n_obs"] = vintage_info["n_test_obs"]

                    all_metrics.append(fold_metrics)

        if len(all_metrics) == 0:
            return pd.DataFrame()

        metrics_df = pd.concat(all_metrics, ignore_index=True)

        # Apply grouping/summarization
        if summarize:
            group_cols = ["wflow_id", "metric"]
            if by_group:
                group_cols.append(self.group_col)
            if by_vintage:
                group_cols.append("vintage_date")

            summary = (
                metrics_df.groupby(group_cols)["value"].agg(["mean", "std", "count"]).reset_index()
            )
            return summary

        if not by_vintage:
            # Average across vintages
            group_cols = ["wflow_id", "metric"]
            if by_group:
                group_cols.append(self.group_col)
            metrics_df = metrics_df.groupby(group_cols)["value"].mean().reset_index()

        if not by_group:
            # Average across groups
            group_cols = ["wflow_id", "metric"]
            if by_vintage:
                group_cols.append("vintage_date")
            metrics_df = metrics_df.groupby(group_cols)["value"].mean().reset_index()

        return metrics_df

    def sensitivity(
        self,
        method: str = "pfi",
        wflow_id: Optional[str] = None,
        variables: Optional[List[str]] = None,
        caveats: bool = True,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """
        Run ``py_sensitivity.sensitivity`` on the fits each group's backtest kept.

        Needs ``fit_backtests_grouped(..., keep_fits=True)``. Each fit is scored
        on that group's point-in-time test frame. There is no group filter
        argument, because ``group`` would collide with PFI's own ``groups``
        method option; filter the returned frame on its ``group`` column.

        Args:
            method: Any method ``py_sensitivity.sensitivity`` accepts.
            wflow_id: One workflow id, or ``None`` for every workflow.
            variables: User-facing variable names to score; ``None`` = all.
            caveats: Forwarded to ``sensitivity``; per-fold caveats are
                collected in ``attrs['caveats']``.
            **kwargs: Method options forwarded to ``sensitivity``.

        Returns:
            Long frame whose first columns are ``[group, wflow_id, fold_idx,
            vintage_date, feature, metric, value]``.

        Raises:
            ValueError: When no fold holds a fit (refit with ``keep_fits=True``)
                or for an unknown ``wflow_id``.
            SensitivityError: From the point-in-time guard or the method, with
                ``wflow_id`` and ``fold_idx`` added to the message.
        """
        from py_backtest.stored_sensitivity import no_fits_error, stored_fit_sensitivity

        if wflow_id is not None and wflow_id not in self.results:
            raise ValueError("Unknown wflow_id %r. Known ids: %s" % (wflow_id, self.workflow_ids))
        selected = self.workflow_ids if wflow_id is None else [wflow_id]
        entries = [
            ({"group": group, "wflow_id": wid}, fold)
            for wid in selected
            for group, group_results in self.results[wid]["groups"].items()
            for fold in group_results["folds"]
        ]
        if not entries:
            raise no_fits_error("BacktestResultsGrouped")
        return stored_fit_sensitivity(
            entries,
            ["group", "wflow_id"],
            "BacktestResultsGrouped",
            method,
            variables,
            caveats,
            kwargs,
        )

    def tidy(self) -> pd.DataFrame:
        """
        Long per-vintage metric frame (broom-style ``tidy``).

        Returns
        -------
        pandas.DataFrame
            Columns ``<group_col>``, ``wflow_id``, ``vintage_date``,
            ``metric``, ``value``, ``n_obs``; one row per group, workflow,
            vintage and metric. The leading column is named by ``group_col``
            (for example ``region``). Failed pairs have no rows.

        Examples
        --------
        >>> results.tidy().head()  # doctest: +SKIP
        """
        cols = [self.group_col, "wflow_id", "vintage_date", "metric", "value", "n_obs"]
        metrics = self.collect_metrics(by_vintage=True, by_group=True)
        if metrics.empty:
            return pd.DataFrame(columns=cols)
        return metrics[cols].reset_index(drop=True)

    def glance(self) -> pd.DataFrame:
        """
        One row per (group, workflow) pair (broom-style ``glance``).

        Returns
        -------
        pandas.DataFrame
            Columns ``<group_col>``, ``wflow_id``, ``n_vintages``,
            ``n_errors``, ``date_col``. Every pair in ``results`` and in
            ``errors`` appears once. A fitted pair has ``n_errors=0`` and
            ``n_vintages`` equal to its fold count; a failed pair has
            ``n_vintages=0`` and ``n_errors=1``.

        Examples
        --------
        >>> results.glance()  # doctest: +SKIP
        """
        rows = []
        seen = set()
        for wflow_id, wf_results in self.results.items():
            for group, group_results in wf_results["groups"].items():
                seen.add((wflow_id, group))
                rows.append(
                    {
                        self.group_col: group,
                        "wflow_id": wflow_id,
                        "n_vintages": len(group_results["folds"]),
                        "n_errors": 1 if (wflow_id, group) in self.errors else 0,
                        "date_col": self.date_col,
                    }
                )
        for wflow_id, group in self.errors:
            if (wflow_id, group) not in seen:
                rows.append(
                    {
                        self.group_col: group,
                        "wflow_id": wflow_id,
                        "n_vintages": 0,
                        "n_errors": 1,
                        "date_col": self.date_col,
                    }
                )
        return pd.DataFrame(
            rows, columns=[self.group_col, "wflow_id", "n_vintages", "n_errors", "date_col"]
        )

    def rank_results(
        self,
        metric: str,
        by_group: bool = False,
        n: int = 5,
        maximize: Optional[bool] = None,
        type: str = "wide",
    ) -> pd.DataFrame:
        """
        Rank workflows by performance.

        Args:
            metric: Metric to rank by (e.g., "rmse", "mae")
            by_group: If True, rank separately per group
            n: Number of top workflows to return
            maximize: True if higher is better (e.g., R-squared), False if lower
                is better (e.g., RMSE), None (default) to infer from the metric
                name via ``py_yardstick.resolve_metric_direction``. An explicit
                bool wins.
            type: ``"wide"`` (default) returns the metric-named columns.
                ``"long"`` returns ``rank, wflow_id, metric, mean, std_err, n``
                (computed over the per-group vintage means, so ``n`` is the
                number of groups), or ``rank, <group_col>, wflow_id, metric,
                mean, std_err, n`` when ``by_group=True`` (computed across that
                group's vintages). ``std_err = std / sqrt(n)``. Any other value
                raises ``ValueError``.

        Returns:
            DataFrame with ranked workflows

        Example:
            >>> # Overall ranking
            >>> top_models = results.rank_results("rmse", n=5)
            >>> # Per-group ranking
            >>> group_rankings = results.rank_results("rmse", by_group=True, n=3)
        """
        _check_rank_type(type)
        if type == "long":
            return self._rank_long(metric, by_group, n, maximize)

        metrics_df = self.collect_metrics(by_vintage=False, by_group=by_group)
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")
        maximize = _maximize_for(metric, maximize)

        if by_group:
            ranked_list = []
            for group in metric_data[self.group_col].unique():
                group_data = metric_data[metric_data[self.group_col] == group]
                group_ranked = (
                    group_data.sort_values("value", ascending=not maximize).head(n).copy()
                )
                group_ranked["rank"] = range(1, len(group_ranked) + 1)
                ranked_list.append(group_ranked[["rank", self.group_col, "wflow_id", "value"]])
            result = pd.concat(ranked_list, ignore_index=True)
            result.rename(columns={"value": metric}, inplace=True)
        else:
            # Overall ranking - average across groups
            summary = metric_data.groupby("wflow_id")["value"].agg(["mean", "std"]).reset_index()
            summary = summary.sort_values("mean", ascending=not maximize).head(n).copy()
            summary["rank"] = range(1, len(summary) + 1)
            result = summary[["rank", "wflow_id", "mean", "std"]]
            result.rename(columns={"mean": f"mean_{metric}", "std": f"std_{metric}"}, inplace=True)

        return result

    def _rank_long(
        self, metric: str, by_group: bool, n: int, maximize: Optional[bool]
    ) -> pd.DataFrame:
        """Long-format ranking: ``mean``, ``std_err`` and ``n`` per workflow (and group)."""
        per_vintage = self.collect_metrics(by_vintage=True, by_group=True)
        metric_data = (
            per_vintage[per_vintage["metric"] == metric] if len(per_vintage) else per_vintage
        )
        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")
        maximize = _maximize_for(metric, maximize)

        def _summarise(frame: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
            out = frame.groupby(keys)["value"].agg(["mean", "std", "count"]).reset_index()
            out["std_err"] = out["std"] / np.sqrt(out["count"])
            return out.rename(columns={"count": "n"})

        if by_group:
            summary = _summarise(metric_data, [self.group_col, "wflow_id"])
            pieces = []
            for group in metric_data[self.group_col].unique():
                part = summary[summary[self.group_col] == group]
                part = part.sort_values("mean", ascending=not maximize).head(n).copy()
                part["rank"] = range(1, len(part) + 1)
                pieces.append(part)
            ranked = pd.concat(pieces, ignore_index=True)
            lead = ["rank", self.group_col, "wflow_id"]
        else:
            group_means = (
                metric_data.groupby(["wflow_id", self.group_col])["value"].mean().reset_index()
            )
            summary = _summarise(group_means, ["wflow_id"])
            ranked = summary.sort_values("mean", ascending=not maximize).head(n).copy()
            ranked["rank"] = range(1, len(ranked) + 1)
            lead = ["rank", "wflow_id"]
        ranked["metric"] = metric
        return ranked[lead + ["metric", "mean", "std_err", "n"]].reset_index(drop=True)

    def compare_groups(
        self,
        metric: str = "rmse",
        maximize: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Compare performance across groups.

        Shows which groups have best/worst forecast accuracy.

        Args:
            metric: Metric to compare (default "rmse")
            maximize: True if higher is better, False if lower is better, None
                (default) to infer from the metric name. An explicit bool wins.

        Returns:
            DataFrame with per-group performance:
            - group: Group identifier
            - mean_metric: Mean metric across workflows
            - std_metric: Std deviation across workflows
            - best_workflow: Best performing workflow for this group
            - worst_workflow: Worst performing workflow for this group
            - rank: Group rank (1 = best)

        Example:
            >>> group_comparison = results.compare_groups("rmse")
            >>> print(group_comparison)
            group    mean_rmse  std_rmse  best_workflow          rank
            North    4.2        0.3       prep_1_rf_1            1
            South    5.1        0.4       prep_2_linear_1        2
        """
        metrics_df = self.collect_metrics(by_vintage=False, by_group=True)
        metric_data = metrics_df[metrics_df["metric"] == metric]

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")
        maximize = _maximize_for(metric, maximize)

        group_stats = []

        for group in metric_data[self.group_col].unique():
            group_data = metric_data[metric_data[self.group_col] == group]

            mean_val = group_data["value"].mean()
            std_val = group_data["value"].std()

            # Find best and worst workflows for this group
            if maximize:
                best_idx = group_data["value"].idxmax()
                worst_idx = group_data["value"].idxmin()
            else:
                best_idx = group_data["value"].idxmin()
                worst_idx = group_data["value"].idxmax()

            best_workflow = group_data.loc[best_idx, "wflow_id"]
            worst_workflow = group_data.loc[worst_idx, "wflow_id"]
            best_value = group_data.loc[best_idx, "value"]
            worst_value = group_data.loc[worst_idx, "value"]

            group_stats.append(
                {
                    self.group_col: group,
                    f"mean_{metric}": round(mean_val, 4),
                    f"std_{metric}": round(std_val, 4),
                    "best_workflow": best_workflow,
                    f"best_{metric}": round(best_value, 4),
                    "worst_workflow": worst_workflow,
                    f"worst_{metric}": round(worst_value, 4),
                    "n_workflows": len(group_data),
                }
            )

        result = pd.DataFrame(group_stats)

        # Add rank (1 = best: lowest mean, or highest mean when maximizing)
        result["rank"] = (
            result[f"mean_{metric}"].rank(method="min", ascending=not maximize).astype(int)
        )
        result = result.sort_values("rank").reset_index(drop=True)

        return result

    def identify_problem_groups(
        self,
        metric: str = "rmse",
        threshold_percentile: float = 75.0,
        maximize: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Find groups with worst performance.

        Identifies groups that may need special attention or
        different modeling approaches.

        Args:
            metric: Metric to evaluate (default "rmse")
            threshold_percentile: Percentile threshold for "problem" groups
                (default 75 = top 25% worst performers)
            maximize: True if higher is better, False if lower is better, None
                (default) to infer from the metric name. An explicit bool wins.

        Returns:
            DataFrame with problem groups:
            - group: Group identifier
            - mean_metric: Mean metric value
            - percentile: Percentile rank (higher = worse)
            - is_problem: Boolean indicator
            - gap_from_best: Distance from the best group, >= 0 in either direction

        Example:
            >>> problems = results.identify_problem_groups("rmse", threshold_percentile=75)
            >>> print(problems[problems["is_problem"]])
        """
        group_comparison = self.compare_groups(metric, maximize=maximize)
        maximize = _maximize_for(metric, maximize)

        # Percentiles run so that a higher value means worse
        values = group_comparison[f"mean_{metric}"].values
        badness = -values if maximize else values
        percentiles = stats.rankdata(badness) / len(values) * 100

        group_comparison["percentile"] = percentiles.round(1)
        group_comparison["is_problem"] = percentiles >= threshold_percentile

        # Calculate gap from best
        mean_col = group_comparison[f"mean_{metric}"]
        best_value = mean_col.max() if maximize else mean_col.min()
        gap = (best_value - mean_col) if maximize else (mean_col - best_value)
        group_comparison["gap_from_best"] = gap.round(4)
        group_comparison["gap_from_best_pct"] = (gap / abs(best_value) * 100).round(2)

        return group_comparison

    def analyze_group_stability(
        self,
        metric: str = "rmse",
        maximize: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Analyze consistency of model rankings across groups.

        Shows if the best model varies significantly by group,
        suggesting potential for group-specific model selection.

        Args:
            metric: Metric to analyze
            maximize: True if higher is better, False if lower is better, None
                (default) to infer from the metric name. An explicit bool wins.

        Returns:
            DataFrame with:
            - wflow_id: Workflow identifier
            - mean_rank: Average rank across groups
            - std_rank: Standard deviation of ranks
            - min_rank: Best rank achieved
            - max_rank: Worst rank achieved
            - rank_consistency: 1 - (std_rank / mean_rank), higher = more consistent

        Example:
            >>> stability = results.analyze_group_stability("rmse")
            >>> # Find models with inconsistent performance
            >>> inconsistent = stability[stability["rank_consistency"] < 0.5]
        """
        metrics_df = self.collect_metrics(by_vintage=False, by_group=True)
        metric_data = metrics_df[metrics_df["metric"] == metric]

        if len(metric_data) == 0:
            raise ValueError(f"Metric '{metric}' not found in results")
        maximize = _maximize_for(metric, maximize)

        # Compute rank per group for each workflow
        workflow_ranks = {}

        for group in metric_data[self.group_col].unique():
            group_data = metric_data[metric_data[self.group_col] == group].copy()
            group_data["rank"] = group_data["value"].rank(method="min", ascending=not maximize)

            for _, row in group_data.iterrows():
                wflow_id = row["wflow_id"]
                if wflow_id not in workflow_ranks:
                    workflow_ranks[wflow_id] = []
                workflow_ranks[wflow_id].append(row["rank"])

        # Compute stability statistics
        stability_stats = []

        for wflow_id, ranks in workflow_ranks.items():
            mean_rank = np.mean(ranks)
            std_rank = np.std(ranks)
            min_rank = np.min(ranks)
            max_rank = np.max(ranks)

            # Consistency score (1 = perfectly consistent, 0 = highly variable)
            if mean_rank > 0:
                consistency = max(0, 1 - (std_rank / mean_rank))
            else:
                consistency = 1.0

            stability_stats.append(
                {
                    "wflow_id": wflow_id,
                    "mean_rank": round(mean_rank, 2),
                    "std_rank": round(std_rank, 2),
                    "min_rank": int(min_rank),
                    "max_rank": int(max_rank),
                    "rank_range": int(max_rank - min_rank),
                    "rank_consistency": round(consistency, 3),
                    "n_groups": len(ranks),
                }
            )

        result = pd.DataFrame(stability_stats)
        return result.sort_values("mean_rank").reset_index(drop=True)

    def get_group_results(self, group: str) -> BacktestResults:
        """
        Get BacktestResults for a specific group.

        Useful for detailed analysis of a single group using
        all BacktestResults methods.

        Args:
            group: Group identifier

        Returns:
            BacktestResults object for the specified group

        Example:
            >>> north_results = results.get_group_results("North")
            >>> drift = north_results.analyze_vintage_drift("rmse")
        """
        if group not in self.groups:
            raise ValueError(f"Group '{group}' not found. Available groups: {self.groups}")

        # Extract results for this group
        group_results = {}

        for wflow_id, wf_results in self.results.items():
            if group in wf_results["groups"]:
                group_results[wflow_id] = wf_results["groups"][group]

        return BacktestResults(group_results, date_column=self.date_col)

    def test_group_differences(
        self, workflow: str, metric: str = "rmse", alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Test if forecast accuracy differs significantly across groups.

        Uses Kruskal-Wallis test (non-parametric ANOVA) to test
        if groups have statistically different performance.

        Args:
            workflow: Workflow ID to analyze
            metric: Metric to test
            alpha: Significance level

        Returns:
            Dictionary with:
            - h_statistic: Kruskal-Wallis H statistic
            - p_value: P-value
            - is_significant: Boolean
            - interpretation: Human-readable result
            - group_medians: Median metric per group

        Example:
            >>> diff_test = results.test_group_differences(
            ...     "prep_1_linear_reg_1", "rmse"
            ... )
            >>> if diff_test["is_significant"]:
            ...     print("Performance differs significantly across groups")
        """
        metrics_df = self.collect_metrics(by_vintage=True, by_group=True)
        metric_data = metrics_df[
            (metrics_df["metric"] == metric) & (metrics_df["wflow_id"] == workflow)
        ]

        if len(metric_data) == 0:
            raise ValueError(f"No data found for workflow '{workflow}' and metric '{metric}'")

        # Collect values per group
        group_values = []
        group_names = []

        for group in metric_data[self.group_col].unique():
            values = metric_data[metric_data[self.group_col] == group]["value"].values
            if len(values) > 0:
                group_values.append(values)
                group_names.append(group)

        if len(group_values) < 2:
            raise ValueError("Need at least 2 groups to test differences")

        # Kruskal-Wallis test
        h_stat, p_value = stats.kruskal(*group_values)

        is_significant = p_value < alpha

        # Compute group medians
        group_medians = {
            name: round(np.median(vals), 4) for name, vals in zip(group_names, group_values)
        }

        if is_significant:
            best_group = min(group_medians, key=group_medians.get)
            interpretation = (
                f"Significant differences across groups (p={p_value:.4f}). "
                f"Best group: {best_group}"
            )
        else:
            interpretation = f"No significant differences across groups (p={p_value:.4f})"

        return {
            "h_statistic": round(h_stat, 4),
            "p_value": round(p_value, 4),
            "is_significant": is_significant,
            "interpretation": interpretation,
            "group_medians": group_medians,
            "n_groups": len(group_values),
            "alpha": alpha,
        }

    def __repr__(self):
        """String representation."""
        n_workflows = len(self.workflow_ids)
        n_groups = len(self.groups)

        # Count total folds
        total_folds = 0
        for wf_results in self.results.values():
            for group_results in wf_results["groups"].values():
                total_folds += len(group_results["folds"])

        return (
            f"BacktestResultsGrouped("
            f"{n_workflows} workflows, "
            f"{n_groups} groups, "
            f"{total_folds} total folds)"
        )
