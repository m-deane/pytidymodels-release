"""Results from WorkflowSet.fit_nested."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .parallel_utils import format_parallel_info, parallel_map, validate_n_jobs
from .ranking import _is_lower_better, _weighted_rank

if TYPE_CHECKING:
    # workflow_set imports this module at runtime.
    from .workflow_set import WorkflowSet


@dataclass
class WorkflowSetNestedResults:
    """
    Results from fitting WorkflowSet with fit_nested().

    Provides group-aware metrics and results analysis across all workflows
    and all groups.

    Attributes:
        results: List of nested fit results per workflow
        workflow_set: The original WorkflowSet
        group_col: Grouping column name
    """

    results: List[Dict[str, Any]]
    workflow_set: "WorkflowSet"  # string: workflow_set imports this module
    group_col: str

    def get_fit(self, wflow_id: str) -> Any:
        """Return the nested fit stored for ``wflow_id``.

        Each successful row stores a ``NestedWorkflowFit`` under ``nested_fit``.
        The dashboard resolves ``wflow_id | group | model`` by calling this and
        then ``NestedWorkflowFit.get_group_fit``.

        Raises
        ------
        KeyError
            If ``wflow_id`` is unknown, or the matching row has no nested fit.
        """
        matches = [row for row in self.results if row.get("wflow_id") == wflow_id]
        if not matches:
            known = [row.get("wflow_id") for row in self.results]
            raise KeyError(f"Workflow {wflow_id!r} not found. Available: {known}")
        for row in matches:
            fitted = row.get("nested_fit")
            if fitted is not None:
                return fitted
        raise KeyError(
            f"Workflow {wflow_id!r} has no fitted object. Result keys: {sorted(matches[0])}"
        )

    def collect_metrics(self, by_group: bool = True, split: str = "all") -> pd.DataFrame:
        """
        Collect metrics across all workflows and groups.

        Args:
            by_group: If True, return metrics per workflow per group.
                     If False, return metrics per workflow (averaged across groups).
            split: Data split to include - "train", "test", or "all" (default: "all")

        Returns:
            DataFrame with metrics

            If by_group=True:
                Columns: wflow_id, group, metric, value, split, preprocessor, model

            If by_group=False:
                Columns: wflow_id, metric, mean, std, n, split, preprocessor, model

        Examples:
            >>> # Get metrics per workflow per group
            >>> metrics = results.collect_metrics(by_group=True)
            >>>
            >>> # Get average metrics per workflow (across groups)
            >>> avg_metrics = results.collect_metrics(by_group=False)
            >>>
            >>> # Get only test metrics
            >>> test_metrics = results.collect_metrics(by_group=True, split='test')
        """
        all_stats = []

        for result in self.results:
            wf_id = result["wflow_id"]
            stats = result.get("stats")

            if stats is None:
                continue  # Skip failed workflows

            stats = stats.copy()
            stats["wflow_id"] = wf_id
            all_stats.append(stats)

        if not all_stats:
            raise ValueError("No valid results to collect metrics from")

        combined = pd.concat(all_stats, ignore_index=True)

        # Filter by split
        if split != "all":
            combined = combined[combined["split"] == split]

        # Filter to only numeric metrics columns before aggregation
        # Select only the columns we need to avoid aggregating metadata columns
        required_cols = ["wflow_id", "group", "metric", "value", "split"]
        available_cols = [col for col in required_cols if col in combined.columns]
        combined_filtered = combined[available_cols].copy()

        if by_group:
            # Return per-group metrics with workflow info
            result_df = combined_filtered[["wflow_id", "group", "metric", "value", "split"]].copy()

            # Add workflow info
            result_df = result_df.merge(
                self.workflow_set.info[["wflow_id", "preprocessor", "model"]],
                on="wflow_id",
                how="left",
            )

            return result_df
        else:
            # Average across groups - ensure value column is numeric
            combined_filtered["value"] = pd.to_numeric(combined_filtered["value"], errors="coerce")

            # Drop any rows where value couldn't be converted
            combined_filtered = combined_filtered.dropna(subset=["value"])

            summary = (
                combined_filtered.groupby(["wflow_id", "metric", "split"])["value"]
                .agg([("mean", "mean"), ("std", "std"), ("n", "count")])
                .reset_index()
            )

            # Add workflow info
            summary = summary.merge(
                self.workflow_set.info[["wflow_id", "preprocessor", "model"]],
                on="wflow_id",
                how="left",
            )

            return summary

    def rank_results(
        self,
        metric: Optional[str] = None,
        split: str = "test",
        by_group: bool = False,
        n: int = 10,
        metrics: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Rank workflows by a single metric or weighted combination of metrics.

        Args:
            metric: Metric to rank by (e.g., 'rmse', 'mae', 'r_squared').
                Required unless ``metrics`` is provided.
            split: Data split to use - 'train', 'test', or 'all' (default: 'test')
            by_group: If True, rank within each group separately.
                     If False, rank by average across groups.
            n: Number of top workflows to return per group (default: 10)
            metrics: Dict of metric_name -> weight for multi-metric weighted ranking.
                Weights are auto-normalized. If provided, 'metric' is ignored.

        Returns:
            DataFrame with ranked workflows.

            Single metric, by_group=False:
                Columns: rank, wflow_id, mean, std, n, preprocessor, model

            Single metric, by_group=True:
                Columns: group, rank, wflow_id, value, preprocessor, model

            Weighted metrics:
                Columns: rank, wflow_id, preprocessor, model, composite_score

        Examples:
            >>> # Rank workflows overall (average across groups)
            >>> ranked = results.rank_results('rmse', by_group=False, n=5)
            >>>
            >>> # Rank workflows within each group
            >>> ranked_by_group = results.rank_results('rmse', by_group=True, n=3)
            >>>
            >>> # Weighted multi-metric ranking
            >>> ranked = results.rank_results(
            ...     metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2},
            ...     n=10,
            ... )
        """
        # Multi-metric weighted ranking path
        if metrics is not None:
            all_metrics = self.collect_metrics(by_group=True, split=split)

            if by_group:
                # Weighted ranking per group
                ranked_parts = []
                for grp in all_metrics["group"].unique():
                    grp_df = all_metrics[all_metrics["group"] == grp].copy()
                    # Rename 'value' -> 'mean' so _weighted_rank can use it
                    grp_df = grp_df.rename(columns={"value": "mean"})
                    id_cols = ["wflow_id", "preprocessor", "model"]
                    try:
                        grp_result = _weighted_rank(grp_df, metrics, id_cols, value_col="mean")
                        grp_result["group"] = grp
                        grp_result = grp_result.head(n)
                        ranked_parts.append(grp_result)
                    except ValueError:
                        continue

                if not ranked_parts:
                    raise ValueError(f"No matching metrics found for split '{split}'")
                return pd.concat(ranked_parts, ignore_index=True)
            else:
                # Average across groups first, then weighted ranking
                avg = (
                    all_metrics.groupby(["wflow_id", "preprocessor", "model", "metric"])["value"]
                    .mean()
                    .reset_index()
                )
                avg = avg.rename(columns={"value": "mean"})
                id_cols = ["wflow_id", "preprocessor", "model"]
                result = _weighted_rank(avg, metrics, id_cols, value_col="mean")
                return result.head(n)

        # Single-metric path
        if metric is None:
            raise ValueError("Must provide either 'metric' or 'metrics' parameter")

        all_metrics = self.collect_metrics(by_group=True, split=split)
        metrics_df = all_metrics[all_metrics["metric"] == metric]

        if metrics_df.empty:
            raise ValueError(f"No data found for metric '{metric}' and split '{split}'")

        ascending = _is_lower_better(metric)

        if by_group:
            # Rank within each group
            ranked = []
            for group in metrics_df["group"].unique():
                group_data = metrics_df[metrics_df["group"] == group].copy()
                group_data = group_data.sort_values("value", ascending=ascending)
                group_data["rank"] = range(1, len(group_data) + 1)
                ranked.append(group_data.head(n))

            result = pd.concat(ranked, ignore_index=True)
            return result[["group", "rank", "wflow_id", "value", "preprocessor", "model"]]
        else:
            # Rank by average across groups
            avg = (
                metrics_df.groupby(["wflow_id", "preprocessor", "model"])["value"]
                .agg([("mean", "mean"), ("std", "std"), ("n", "count")])
                .reset_index()
            )

            avg = avg.sort_values("mean", ascending=ascending)
            avg["rank"] = range(1, len(avg) + 1)

            result = avg.head(n)
            return result[["rank", "wflow_id", "mean", "std", "n", "preprocessor", "model"]]

    def extract_best_workflow(
        self, metric: str, split: str = "test", by_group: bool = False
    ) -> Union[str, pd.DataFrame]:
        """
        Extract best performing workflow(s).

        Args:
            metric: Metric to optimize (e.g., 'rmse', 'mae', 'r_squared')
            split: Data split to use - 'train', 'test', or 'all' (default: 'test')
            by_group: If True, return best workflow per group.
                     If False, return single best workflow overall.

        Returns:
            If by_group=False: workflow_id (str) - single best workflow overall

            If by_group=True: DataFrame with columns:
                group, wflow_id, value, preprocessor, model

        Examples:
            >>> # Get single best workflow overall
            >>> best_wf_id = results.extract_best_workflow('rmse')
            >>> print(best_wf_id)  # 'formula_1_rf_2'
            >>>
            >>> # Get best workflow per group
            >>> best_by_group = results.extract_best_workflow('rmse', by_group=True)
            >>> print(best_by_group)
            >>>   group      wflow_id         value  preprocessor  model
            >>>   Germany    formula_2_rf_2   1.20   formula       rand_forest
            >>>   France     formula_3_xgb_3  1.55   formula       boost_tree
        """
        ranked = self.rank_results(metric, split, by_group=by_group, n=1)

        if by_group:
            return ranked[["group", "wflow_id", "value", "preprocessor", "model"]]
        else:
            return ranked.iloc[0]["wflow_id"]

    def collect_outputs(self) -> pd.DataFrame:
        """
        Collect all outputs (actuals, fitted, forecast, residuals) from all workflows.

        Returns:
            DataFrame with outputs from all workflows and groups
            Columns include: wflow_id, group, actuals, fitted, forecast, residuals, split

        Examples:
            >>> outputs = results.collect_outputs()
            >>> # Filter to specific workflow and group
            >>> wf_group = outputs[
            ...     (outputs['wflow_id'] == 'formula_1_rf_2') &
            ...     (outputs['group'] == 'Germany')
            ... ]
        """
        all_outputs = []

        for result in self.results:
            wf_id = result["wflow_id"]
            outputs = result.get("outputs")

            if outputs is None:
                continue  # Skip failed workflows

            outputs = outputs.copy()
            outputs["wflow_id"] = wf_id
            all_outputs.append(outputs)

        if not all_outputs:
            raise ValueError("No valid results to collect outputs from")

        return pd.concat(all_outputs, ignore_index=True)

    def extract_outputs(self) -> tuple:
        """
        Extract all outputs, coefficients, and stats from all workflows.

        Returns the standard three-DataFrame pattern used throughout py-tidymodels.

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames:
            - outputs: Observation-level data (actuals, fitted, forecast, residuals)
            - coefficients: Model parameters/importances for all workflows and groups
            - stats: Aggregated metrics for all workflows and groups

        Examples:
            >>> # Get all three DataFrames
            >>> outputs, coefs, stats = results.extract_outputs()
            >>>
            >>> # Filter outputs to specific workflow
            >>> wf_outputs = outputs[outputs['wflow_id'] == 'formula_1_rf_2']
            >>>
            >>> # Filter coefficients to specific group
            >>> group_coefs = coefs[coefs['group'] == 'Germany']
            >>>
            >>> # Get test statistics
            >>> test_stats = stats[stats['split'] == 'test']
        """
        # Collect outputs
        all_outputs = []
        for result in self.results:
            wf_id = result["wflow_id"]
            outputs = result.get("outputs")

            if outputs is None:
                continue

            outputs = outputs.copy()
            outputs["wflow_id"] = wf_id

            # FIX: Ensure generic 'group' column matches specific group column
            # This handles cases where 'group' is 'global' but self.group_col has actual values
            if self.group_col in outputs.columns and "group" in outputs.columns:
                outputs["group"] = outputs[self.group_col]

            all_outputs.append(outputs)

        if not all_outputs:
            outputs_df = pd.DataFrame()
        else:
            outputs_df = pd.concat(all_outputs, ignore_index=True)

        # Collect coefficients
        all_coefs = []
        for result in self.results:
            wf_id = result["wflow_id"]
            coefs = result.get("coefs")

            if coefs is None:
                continue

            coefs = coefs.copy()
            coefs["wflow_id"] = wf_id

            # F-024: Normalize coefficient schema before concat. sklearn engines
            # emit 'variable'/'coefficient' while PyMC/Bayesian engines emit
            # 'term'/'estimate'. Concatenating without normalizing produces two
            # half-populated columns ('variable' and 'term') so downstream code
            # filtering on coefs['variable'] silently drops every Bayesian row.
            # Map the PyMC names onto the sklearn contract (keeping std_error /
            # lower_ci / upper_ci, which both schemas already share) so the result
            # has a single 'variable' column with no NaN gaps and no dropped rows.
            rename_map = {}
            if "term" in coefs.columns and "variable" not in coefs.columns:
                rename_map["term"] = "variable"
            if "estimate" in coefs.columns and "coefficient" not in coefs.columns:
                rename_map["estimate"] = "coefficient"
            if rename_map:
                coefs = coefs.rename(columns=rename_map)

            # FIX: Ensure generic 'group' column matches specific group column
            # This handles cases where 'group' is 'global' but self.group_col has actual values
            if self.group_col in coefs.columns and "group" in coefs.columns:
                coefs["group"] = coefs[self.group_col]

            all_coefs.append(coefs)

        if not all_coefs:
            coefs_df = pd.DataFrame()
        else:
            coefs_df = pd.concat(all_coefs, ignore_index=True)

        # Collect stats (use existing collect_metrics with all splits)
        try:
            stats_df = self.collect_metrics(by_group=True, split="all")
        except ValueError:
            # No valid results
            stats_df = pd.DataFrame()

        return (outputs_df, coefs_df, stats_df)

    def extract_formulas(self) -> pd.DataFrame:
        """
        Extract actual formulas from all workflows for all groups.

        Returns a DataFrame showing the ACTUAL formula used by each workflow
        for each group after all preprocessing. This is critical when using
        supervised feature selection steps (like step_select_corr, step_select_vif),
        which may select different features per group.

        The returned formulas reflect the features that actually made it through
        preprocessing, not the original formula before feature selection.

        Returns:
            DataFrame with columns:
            - wflow_id: Workflow identifier
            - group: Group name
            - formula: Actual formula with features that survived preprocessing
            - n_features: Number of predictor features
            - preprocessor: Preprocessor type (formula or recipe)
            - model: Model type

        Examples:
            >>> # Get formulas from all workflows
            >>> formulas_df = results.extract_formulas()
            >>> print(formulas_df)
               wflow_id   group          formula  n_features preprocessor      model
            0  prep_1...     USA      y ~ x1 + x2           2       recipe  linear_reg
            1  prep_1... Germany          y ~ x1           1       recipe  linear_reg
            2  prep_2...     USA  y ~ x1 + x2 + x3           3       recipe rand_forest

            >>> # Filter to specific workflow
            >>> wf1_formulas = formulas_df[formulas_df['wflow_id'] == 'prep_1_linear_reg_1']

            >>> # Check if formulas differ across groups
            >>> formulas_df.groupby('wflow_id')['formula'].nunique()

            >>> # See which groups have different feature counts
            >>> formulas_df.pivot(index='wflow_id', columns='group', values='n_features')
        """
        all_formulas = []

        for result in self.results:
            wf_id = result["wflow_id"]
            nested_fit = result.get("nested_fit")

            if nested_fit is None:
                continue  # Skip failed workflows

            # Extract ACTUAL formula from each group's fit
            # This shows which features the MODEL actually used (critical for supervised feature selection)
            for group_name, wf_fit in nested_fit.group_fits.items():
                try:
                    # Get original formula for outcome variable name
                    original_formula = wf_fit.extract_formula()
                    outcome_name = original_formula.split("~")[0].strip()

                    # Get ACTUAL feature names from the fitted model
                    # This is more reliable than preprocessing because it shows what the model ACTUALLY used
                    model_fit = wf_fit.fit  # The ModelFit object
                    predictor_cols = None

                    if hasattr(model_fit, "fit_data"):
                        fit_data = model_fit.fit_data

                        # Try sklearn-based engines first (store X_train DataFrame)
                        if "X_train" in fit_data:
                            X_train = fit_data["X_train"]

                            if isinstance(X_train, pd.DataFrame):
                                # Get column names from the actual training data used by model
                                # This reflects what survived ALL preprocessing including feature selection
                                predictor_cols = [
                                    col
                                    for col in X_train.columns
                                    if col != "Intercept"  # Exclude patsy's Intercept column
                                ]
                            else:
                                # X_train is array, can't get column names
                                n_features = X_train.shape[1] if hasattr(X_train, "shape") else 0

                        # Try time series engines (store exog_vars list)
                        elif "exog_vars" in fit_data:
                            exog_vars = fit_data["exog_vars"]

                            if isinstance(exog_vars, list):
                                # Time series models store exogenous variable names as list
                                predictor_cols = exog_vars
                            else:
                                # Unexpected format
                                pass

                    # Fallback if we couldn't extract features
                    if predictor_cols is None:
                        formula = original_formula
                        n_features = formula.count("+") + 1 if "+" in formula else 1

                    # Reconstruct formula with actual features
                    if predictor_cols is not None:
                        if len(predictor_cols) == 0:
                            formula = f"{outcome_name} ~ 1"  # Intercept only
                            n_features = 0
                        else:
                            formula = f"{outcome_name} ~ {' + '.join(predictor_cols)}"
                            n_features = len(predictor_cols)

                    all_formulas.append(
                        {
                            "wflow_id": wf_id,
                            "group": group_name,
                            "formula": formula,
                            "n_features": n_features,
                        }
                    )
                except Exception as e:
                    # If extraction fails, skip this group
                    warnings.warn(f"Failed to extract formula for {wf_id}, {group_name}: {e}")
                    continue

        # Create DataFrame
        formulas_df = pd.DataFrame(all_formulas)

        # Add workflow info from workflow_set
        if not formulas_df.empty:
            formulas_df = formulas_df.merge(
                self.workflow_set.info[["wflow_id", "preprocessor", "model"]],
                on="wflow_id",
                how="left",
            )

        return formulas_df

    def autoplot(
        self, metric: str, split: str = "test", by_group: bool = False, top_n: int = 10
    ) -> plt.Figure:
        """
        Plot workflow comparison results.

        Args:
            metric: Metric to plot (e.g., 'rmse', 'mae')
            split: Data split to plot - 'train', 'test', or 'all'
            by_group: If True, create separate plot per group.
                     If False, plot average across groups.
            top_n: Number of top workflows to show

        Returns:
            matplotlib Figure object

        Examples:
            >>> # Plot average performance across groups
            >>> fig = results.autoplot('rmse', by_group=False, top_n=10)
            >>> plt.show()
            >>>
            >>> # Plot performance per group
            >>> fig = results.autoplot('rmse', by_group=True, top_n=5)
            >>> plt.show()
        """
        if by_group:
            # Create subplot for each group
            metrics_df = self.collect_metrics(by_group=True, split=split)
            metrics_df = metrics_df[metrics_df["metric"] == metric]

            groups = sorted(metrics_df["group"].unique())
            n_groups = len(groups)

            # Calculate subplot layout
            n_cols = min(3, n_groups)
            n_rows = (n_groups + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
            if n_groups == 1:
                axes = [axes]
            else:
                axes = axes.flatten() if n_rows > 1 else list(axes)

            # Determine if we want to minimize or maximize
            ascending = _is_lower_better(metric)

            for i, group in enumerate(groups):
                ax = axes[i]
                group_data = metrics_df[metrics_df["group"] == group].copy()
                group_data = group_data.sort_values("value", ascending=ascending).head(top_n)

                # Create bar plot
                x = np.arange(len(group_data))
                bars = ax.barh(x, group_data["value"], alpha=0.7)

                # Color by model type
                model_types = group_data["model"].unique()
                colors = plt.cm.Set3(np.linspace(0, 1, len(model_types)))
                color_map = dict(zip(model_types, colors))

                for j, (idx, row) in enumerate(group_data.iterrows()):
                    bars[j].set_color(color_map[row["model"]])

                # Set labels
                ax.set_yticks(x)
                ax.set_yticklabels(group_data["wflow_id"], fontsize=8)
                ax.set_xlabel(metric.upper(), fontsize=10)
                ax.set_title(f"{group}", fontsize=12, fontweight="bold")
                ax.invert_yaxis()
                ax.grid(axis="x", alpha=0.3)

            # Remove empty subplots
            for i in range(n_groups, len(axes)):
                fig.delaxes(axes[i])

            # Add legend to first subplot
            if n_groups > 0:
                legend_elements = [
                    plt.Rectangle((0, 0), 1, 1, fc=color_map[model]) for model in model_types
                ]
                axes[0].legend(
                    legend_elements,
                    model_types,
                    title="Model",
                    loc="best",
                    frameon=True,
                    fontsize=8,
                )

            plt.suptitle(
                f"Workflow Comparison by Group: {metric.upper()} ({split})",
                fontsize=14,
                fontweight="bold",
                y=1.00,
            )
            plt.tight_layout()

        else:
            # Plot average across groups
            metrics_df = self.collect_metrics(by_group=False, split=split)
            metrics_df = metrics_df[metrics_df["metric"] == metric]

            # Determine if we want to minimize or maximize
            ascending = _is_lower_better(metric)

            metrics_df = metrics_df.sort_values("mean", ascending=ascending).head(top_n)

            # Create plot
            fig, ax = plt.subplots(figsize=(10, max(6, len(metrics_df) * 0.4)))

            # Create bar plot with error bars
            x = np.arange(len(metrics_df))
            bars = ax.barh(x, metrics_df["mean"], xerr=metrics_df["std"], capsize=5, alpha=0.7)

            # Color by model type
            model_types = metrics_df["model"].unique()
            colors = plt.cm.Set3(np.linspace(0, 1, len(model_types)))
            color_map = dict(zip(model_types, colors))

            for i, (idx, row) in enumerate(metrics_df.iterrows()):
                bars[i].set_color(color_map[row["model"]])

            # Set labels
            ax.set_yticks(x)
            ax.set_yticklabels(metrics_df["wflow_id"])
            ax.set_xlabel(f"{metric.upper()} (mean ± std)", fontsize=12)
            ax.set_title(
                f"Workflow Comparison (Avg Across Groups): {metric.upper()} ({split})",
                fontsize=14,
                fontweight="bold",
            )
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=0.3)

            # Add legend
            legend_elements = [
                plt.Rectangle((0, 0), 1, 1, fc=color_map[model]) for model in model_types
            ]
            ax.legend(legend_elements, model_types, title="Model Type", loc="best", frameon=True)

            plt.tight_layout()

        return fig

    def evaluate(
        self,
        test_data: pd.DataFrame,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
    ) -> "WorkflowSetNestedResults":
        """
        Evaluate all workflows on test data.

        Calls evaluate() on each nested workflow fit to compute test metrics.
        Updates the results in place and returns self for method chaining.

        Each workflow's ``evaluate()`` + ``extract_outputs()`` is independent,
        so the work is dispatched across workflows via ``parallel_map`` (loky
        backend), mirroring ``WorkflowSet.fit_nested()``. The unit of
        parallelism is the workflow, not the group, so no nested parallelism is
        introduced. ``n_jobs=None``/``1`` runs sequentially in-process
        (unchanged default behaviour).

        Args:
            test_data: Test data DataFrame with group column
            n_jobs: Number of parallel workers across workflows. None or 1 for
                sequential execution (default), -1 for all cores, -2 for all
                but one.
            verbose: If True, print parallelism info and per-workflow errors.
            show_progress: If True, show a tqdm progress bar.
            suppress_warnings: If True, suppress the verbose info and the
                per-workflow error messages.

        Returns:
            Self (for method chaining)

        Examples:
            >>> # Fit on training data
            >>> results = wf_set.fit_nested(train_data, group_col='country')
            >>>
            >>> # Evaluate on test data (parallel across workflows)
            >>> results = results.evaluate(test_data, n_jobs=-1)
            >>>
            >>> # Now collect_metrics includes both train and test splits
            >>> metrics = results.collect_metrics(split='test')
        """
        # Only workflows with a successful fit need evaluation.
        eval_indices = [
            i for i, result in enumerate(self.results) if result.get("nested_fit") is not None
        ]

        if not eval_indices:
            return self

        # Resolve parallelism (same pattern as fit_nested).
        effective_n_jobs = validate_n_jobs(
            n_jobs, len(eval_indices), verbose=verbose and not suppress_warnings
        )

        if verbose and not suppress_warnings:
            info = format_parallel_info(effective_n_jobs, len(eval_indices), "workflows")
            print(info)

        # Worker runs in a separate loky process, so it must not touch ``self``.
        # Each work item carries only its own nested_fit (not the whole result
        # set), so workers pickle just the fit they evaluate. ``test_data`` is
        # captured once in the closure.
        def _evaluate_one(item):
            idx, nested_fit = item
            evaluated_fit = nested_fit.evaluate(test_data)
            outputs, coefs, stats = evaluated_fit.extract_outputs()
            return idx, evaluated_fit, outputs, coefs, stats

        work_items = [(i, self.results[i]["nested_fit"]) for i in eval_indices]

        mapped = parallel_map(
            _evaluate_one,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose and not suppress_warnings,
            desc="Evaluating workflows",
            return_exceptions=True,
            show_progress=show_progress,
        )

        # Fold results back into self.results in the main process. parallel_map
        # preserves input order, so mapped[k] corresponds to eval_indices[k].
        for idx, mapped_result in zip(eval_indices, mapped):
            if isinstance(mapped_result, Exception):
                # Keep original results if evaluation fails (prior behaviour),
                # but record the failure and warn so callers (e.g. the
                # dashboard, which captures UserWarnings) do not present
                # train-only results as if the test evaluation succeeded.
                self.results[idx]["evaluate_error"] = repr(mapped_result)
                self._fill_deferred_outputs(idx)
                warnings.warn(
                    f"evaluate() failed for {self.results[idx]['wflow_id']}: "
                    f"{mapped_result}; its results contain no test split.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            ridx, evaluated_fit, outputs, coefs, stats = mapped_result
            self.results[ridx]["nested_fit"] = evaluated_fit
            self.results[ridx]["outputs"] = outputs
            self.results[ridx]["coefs"] = coefs
            self.results[ridx]["stats"] = stats
            self.results[ridx].pop("outputs_deferred", None)

        return self

    def _fill_deferred_outputs(self, idx: int) -> None:
        """Extract a result's train-only outputs if ``fit_nested(defer_outputs=True)`` skipped them.

        This is what ``fit_nested`` would have stored, so a failed evaluation
        leaves the same results with or without ``defer_outputs``.
        """
        result = self.results[idx]
        if not result.pop("outputs_deferred", False):
            return
        nested_fit = result.get("nested_fit")
        if nested_fit is None:
            return
        try:
            result["outputs"], result["coefs"], result["stats"] = nested_fit.extract_outputs()
        except Exception as exc:
            # fit_nested records a failed fit-time extract as a failed workflow.
            result["nested_fit"] = None
            result["error"] = str(exc)
