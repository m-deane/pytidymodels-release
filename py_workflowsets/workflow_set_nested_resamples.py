"""Results from WorkflowSet.fit_nested_resamples / fit_global_resamples."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

import matplotlib.pyplot as plt
import pandas as pd

from .ranking import _is_lower_better, _weighted_rank

if TYPE_CHECKING:
    # workflow_set imports this module at runtime.
    from .workflow_set import WorkflowSet


@dataclass
class WorkflowSetNestedResamples:
    """
    Results from fit_nested_resamples() or fit_global_resamples().

    Contains CV evaluation results for each workflow across each group.

    Attributes:
        results: List of dictionaries with CV results per (workflow, group)
        workflow_set: The original WorkflowSet
        group_col: Name of the group column
        metrics: The metric set used for evaluation
    """

    results: List[Dict[str, Any]]
    workflow_set: "WorkflowSet"  # string: workflow_set imports this module
    group_col: str
    metrics: Any

    def collect_metrics(self, by_group: bool = True, summarize: bool = True) -> pd.DataFrame:
        """
        Collect metrics from CV evaluations.

        Args:
            by_group: If True, return metrics per group; if False, average across groups
            summarize: If True, average across CV folds; if False, return fold-level metrics

        Returns:
            DataFrame with metrics

        Examples:
            >>> # Average metrics per group
            >>> metrics_by_group = results.collect_metrics(by_group=True, summarize=True)
            >>>
            >>> # Average across all groups
            >>> metrics_overall = results.collect_metrics(by_group=False, summarize=True)
            >>>
            >>> # Fold-level metrics per group
            >>> fold_metrics = results.collect_metrics(by_group=True, summarize=False)
        """
        all_metrics = []

        for result in self.results:
            fold_metrics = result["fold_metrics"]

            if summarize:
                # Average across folds
                summary = (
                    fold_metrics.groupby(["wflow_id", "group", "metric"])["value"]
                    .agg(["mean", "std", "count"])
                    .reset_index()
                )
                summary.columns = ["wflow_id", "group", "metric", "mean", "std", "n"]
                all_metrics.append(summary)
            else:
                # Keep fold-level detail
                all_metrics.append(fold_metrics)

        if not all_metrics:
            return pd.DataFrame()

        metrics_df = pd.concat(all_metrics, ignore_index=True)

        if not by_group and summarize:
            # Average across groups
            grouped = (
                metrics_df.groupby(["wflow_id", "metric"])
                .agg({"mean": "mean", "std": "mean", "n": "sum"})
                .reset_index()
            )
            grouped["group"] = "global"
            metrics_df = grouped

        # Add workflow info
        metrics_df = metrics_df.merge(
            self.workflow_set.info[["wflow_id", "preprocessor", "model"]], on="wflow_id", how="left"
        )

        return metrics_df

    def rank_results(
        self,
        metric: Optional[str] = "rmse",
        metrics: Optional[Dict[str, float]] = None,
        by_group: bool = False,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Rank workflows by CV performance using a single metric or weighted combination.

        Args:
            metric: Metric to rank by (default: 'rmse'). Ignored if ``metrics`` is provided.
            metrics: Dict of metric_name -> weight for multi-metric weighted ranking.
                Weights are auto-normalized. If provided, 'metric' is ignored.
            by_group: If True, rank per group; if False, rank overall
            n: Number of top workflows to return

        Returns:
            DataFrame with ranked workflows

        Examples:
            >>> # Top 10 workflows overall
            >>> top_overall = results.rank_results('rmse', by_group=False, n=10)
            >>>
            >>> # Top 5 workflows per group
            >>> top_per_group = results.rank_results('rmse', by_group=True, n=5)
            >>>
            >>> # Weighted multi-metric ranking
            >>> ranked = results.rank_results(
            ...     metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2},
            ...     n=10,
            ... )
        """
        # Multi-metric weighted ranking path
        if metrics is not None:
            all_metrics_df = self.collect_metrics(by_group=by_group, summarize=True)
            id_cols = ["wflow_id", "preprocessor", "model"]

            if by_group:
                ranked_parts = []
                for grp in all_metrics_df["group"].unique():
                    grp_df = all_metrics_df[all_metrics_df["group"] == grp].copy()
                    try:
                        grp_result = _weighted_rank(grp_df, metrics, id_cols, value_col="mean")
                        grp_result["group"] = grp
                        grp_result = grp_result.head(n)
                        ranked_parts.append(grp_result)
                    except ValueError:
                        continue
                if not ranked_parts:
                    raise ValueError("No matching metrics found in CV results")
                return pd.concat(ranked_parts, ignore_index=True)
            else:
                result = _weighted_rank(all_metrics_df, metrics, id_cols, value_col="mean")
                return result.head(n)

        # Single-metric path
        all_metrics_df = self.collect_metrics(by_group=by_group, summarize=True)
        metric_df = all_metrics_df[all_metrics_df["metric"] == metric].copy()

        # Raise (with the available metric names) for an unknown metric rather than
        # silently returning an empty frame, mirroring the sibling rank_results methods.
        if metric_df.empty:
            available = sorted(all_metrics_df["metric"].unique().tolist())
            raise ValueError(
                f"Metric '{metric}' not found in results. Available metrics: {available}"
            )

        # Respect metric direction: ascending=True for lower-is-better
        ascending = _is_lower_better(metric)

        if by_group:
            metric_df["rank"] = metric_df.groupby("group")["mean"].rank(
                method="min", ascending=ascending
            )
            ranked = metric_df[metric_df["rank"] <= n].sort_values(["group", "rank"])
        else:
            metric_df["rank"] = metric_df["mean"].rank(method="min", ascending=ascending)
            ranked = metric_df[metric_df["rank"] <= n].sort_values("rank")

        cols = ["group", "rank", "wflow_id", "mean", "std", "preprocessor", "model"]
        available_cols = [c for c in cols if c in ranked.columns]
        return ranked[available_cols]

    def extract_best_workflow(
        self, metric: str = "rmse", by_group: bool = False
    ) -> Union[str, pd.DataFrame]:
        """
        Extract ID of best workflow.

        Args:
            metric: Metric to use for selection
            by_group: If True, return best per group; if False, return single best

        Returns:
            If by_group=False: workflow ID string
            If by_group=True: DataFrame with best workflow per group

        Examples:
            >>> # Best workflow overall
            >>> best_id = results.extract_best_workflow('rmse', by_group=False)
            >>>
            >>> # Best workflow per group
            >>> best_by_group = results.extract_best_workflow('rmse', by_group=True)
        """
        ranked = self.rank_results(metric=metric, by_group=by_group, n=1)

        if by_group:
            return ranked[["group", "wflow_id", "mean", "preprocessor", "model"]]
        else:
            return ranked.iloc[0]["wflow_id"]

    def autoplot(self, metric: str = "rmse", by_group: bool = False, top_n: int = 10):
        """
        Plot CV performance comparison.

        Args:
            metric: Metric to plot
            by_group: If True, separate subplot per group
            top_n: Number of top workflows to show

        Returns:
            Matplotlib figure

        Examples:
            >>> # Overall comparison with error bars
            >>> fig = results.autoplot('rmse', by_group=False, top_n=10)
            >>> plt.show()
            >>>
            >>> # Per-group comparison
            >>> fig = results.autoplot('rmse', by_group=True, top_n=5)
            >>> plt.show()
        """
        import matplotlib.pyplot as plt

        metrics = self.collect_metrics(by_group=by_group, summarize=True)
        metric_df = metrics[metrics["metric"] == metric].copy()

        # Honor metric direction so "Top N" is genuinely the best N: minimize-better
        # metrics (rmse/mae/...) sort ascending, maximize-better metrics (r_squared,
        # coverage, ...) sort descending. Without this, a maximize-better metric would
        # plot the WORST models as the "Top N".
        ascending = _is_lower_better(metric)

        if by_group:
            groups = metric_df["group"].unique()
            n_groups = len(groups)
            ncols = min(3, n_groups)
            nrows = (n_groups + ncols - 1) // ncols

            fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
            axes = axes.flatten() if n_groups > 1 else [axes]

            for i, group in enumerate(groups):
                group_df = (
                    metric_df[metric_df["group"] == group]
                    .sort_values("mean", ascending=ascending)
                    .head(top_n)
                )

                ax = axes[i]
                ax.barh(range(len(group_df)), group_df["mean"], xerr=group_df["std"])
                ax.set_yticks(range(len(group_df)))
                ax.set_yticklabels(group_df["wflow_id"], fontsize=8)
                ax.set_xlabel(metric.upper())
                ax.set_title(f"{group}", fontweight="bold")
                ax.invert_yaxis()

            # Hide unused subplots
            for i in range(n_groups, len(axes)):
                axes[i].set_visible(False)

            plt.tight_layout()
        else:
            # Overall plot
            top_workflows = metric_df.sort_values("mean", ascending=ascending).head(top_n)

            fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
            ax.barh(range(len(top_workflows)), top_workflows["mean"], xerr=top_workflows["std"])
            ax.set_yticks(range(len(top_workflows)))
            ax.set_yticklabels(top_workflows["wflow_id"], fontsize=10)
            ax.set_xlabel(f"{metric.upper()} (mean ± std across CV folds & groups)", fontsize=12)
            ax.set_title(
                f"Top {top_n} Workflows by CV {metric.upper()}", fontsize=14, fontweight="bold"
            )
            ax.invert_yaxis()
            plt.tight_layout()

        return fig

    def compare_train_cv(
        self, train_stats: pd.DataFrame, metrics: Optional[list] = None
    ) -> pd.DataFrame:
        """
        Compare training metrics with CV metrics to identify overfitting.

        This helper method combines training performance (from extract_outputs() stats)
        with CV performance (from collect_metrics()) to provide a comprehensive view
        of workflow generalization.

        Args:
            train_stats: DataFrame from extract_outputs()[2] containing training metrics
                        Must have columns: wflow_id, group, and metric columns (rmse, mae, r_squared, etc.)
                        Can be in long format (metric/value columns) or wide format (individual metric columns)
            metrics: List of metrics to compare (default: ['rmse', 'mae', 'r_squared'])

        Returns:
            DataFrame with columns:
                - wflow_id: Workflow identifier
                - group: Group name
                - {metric}_train: Training metric value (optimistic, in-sample)
                - {metric}_cv: CV metric value (realistic, out-of-sample)
                - {metric}_overfit_ratio: Ratio of CV/train (>1.2 indicates overfitting)
                - fit_quality: Status flag ('🟢 Good Generalization', '🟡 Moderate Overfit', etc.)

        Examples:
            >>> # Get training stats from fitted workflows
            >>> outputs, coeffs, wfset_stats = wf_set.extract_outputs()
            >>>
            >>> # Compare with CV results
            >>> comparison = cv_results.compare_train_cv(wfset_stats)
            >>>
            >>> # View workflows with overfitting issues
            >>> overfit = comparison[comparison['rmse_overfit_ratio'] > 1.2]
            >>>
            >>> # Top workflows by CV performance (per group)
            >>> best = comparison.sort_values(['group', 'rmse_cv']).groupby('group').head(5)

        Notes:
            - Training metrics show in-sample fit (optimistic)
            - CV metrics show out-of-sample generalization (realistic)
            - Overfit ratio >1.2 suggests moderate overfitting
            - Overfit ratio >1.5 suggests severe overfitting
            - Good models have ratio close to 1.0 (similar train/CV performance)
        """
        if metrics is None:
            metrics = ["rmse", "mae", "r_squared"]

        # Check if train_stats is in long format (metric, value columns) or wide format
        if "metric" in train_stats.columns and "value" in train_stats.columns:
            # Long format - pivot to wide
            train_wide = (
                train_stats[train_stats["metric"].isin(metrics)]
                .pivot_table(index=["wflow_id", "group"], columns="metric", values="value")
                .reset_index()
            )
        else:
            # Already in wide format
            train_wide = train_stats.copy()

        # Validate required columns exist
        required_cols = ["wflow_id", "group"] + metrics
        missing_cols = [col for col in required_cols if col not in train_wide.columns]
        if missing_cols:
            raise ValueError(f"train_stats missing required columns: {missing_cols}")

        # Step 1: Aggregate training metrics (in-sample)
        train_summary = (
            train_wide.groupby(["wflow_id", "group"])[metrics]
            .mean()
            .add_suffix("_train")
            .reset_index()
        )

        # Step 2: Get CV metrics (out-of-sample) - always test metrics from CV folds
        cv_metrics = self.collect_metrics(by_group=True, summarize=True)

        # Pivot CV metrics to wide format
        cv_summary = cv_metrics.pivot_table(
            index=["wflow_id", "group"], columns="metric", values="mean"
        ).reset_index()

        # Only keep requested metrics, add _cv suffix
        cv_cols_to_keep = ["wflow_id", "group"] + [m for m in metrics if m in cv_summary.columns]
        cv_summary = cv_summary[cv_cols_to_keep].copy()

        # Add _cv suffix to metric columns
        rename_dict = {m: f"{m}_cv" for m in metrics if m in cv_summary.columns}
        cv_summary = cv_summary.rename(columns=rename_dict)

        # Step 3: Merge training and CV metrics
        comparison = train_summary.merge(cv_summary, on=["wflow_id", "group"], how="outer")

        # Step 4: Add overfitting indicators for each metric
        for metric in metrics:
            train_col = f"{metric}_train"
            cv_col = f"{metric}_cv"

            if train_col in comparison.columns and cv_col in comparison.columns:
                # For metrics where lower is better (rmse, mae)
                if metric.lower() in ["rmse", "mae", "mape", "smape", "mse"]:
                    comparison[f"{metric}_overfit_ratio"] = (
                        comparison[cv_col] / comparison[train_col]
                    )
                # For metrics where higher is better (r_squared)
                elif metric.lower() in ["r_squared", "r2", "accuracy"]:
                    comparison[f"{metric}_generalization_drop"] = (
                        comparison[train_col] - comparison[cv_col]
                    )

        # Step 5: Add overall fit quality status (based on RMSE if available)
        if "rmse_overfit_ratio" in comparison.columns:
            comparison["fit_quality"] = comparison["rmse_overfit_ratio"].apply(
                lambda x: (
                    "🔴 Severe Overfit"
                    if pd.notna(x) and x > 1.5
                    else (
                        "🟡 Moderate Overfit"
                        if pd.notna(x) and x > 1.2
                        else (
                            "🟢 Good Generalization"
                            if pd.notna(x) and x < 1.1
                            else "⚪ Normal" if pd.notna(x) else "❓ Unknown"
                        )
                    )
                )
            )

        # Step 6: Sort by CV performance (most important metric)
        primary_metric = metrics[0]  # Usually rmse
        cv_col = f"{primary_metric}_cv"
        if cv_col in comparison.columns:
            # Sort ascending for metrics where lower is better
            ascending = primary_metric.lower() in ["rmse", "mae", "mape", "smape", "mse"]
            comparison = comparison.sort_values([cv_col], ascending=ascending)

        return comparison
