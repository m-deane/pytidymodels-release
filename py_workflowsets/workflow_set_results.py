"""Results from fitting or tuning a WorkflowSet."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .derringer import _derringer_desirability
from .metric_set import MetricSet, _resolve_primary_metric
from .ranking import _is_lower_better, _weighted_rank

if TYPE_CHECKING:
    # workflow_set imports this module at runtime.
    from .workflow_set import WorkflowSet


@dataclass
class WorkflowSetResults:
    """
    Results from fitting a WorkflowSet.

    Attributes:
        results: List of dictionaries containing results for each workflow
        workflow_set: The original WorkflowSet
        metrics: The metric set used for evaluation
        errors: Dictionary mapping workflow IDs that failed to fit/tune to
            their error message. Populated regardless of ``suppress_warnings``
            (mirrors ``BacktestResults.errors``) so a workflow that failed is
            never silently absent with no trace -- check ``results.errors``
            to detect and diagnose dropped workflows before trusting
            ``collect_metrics()`` / ``rank_results()`` / ``promote()`` /
            ``pct_improvement_over_baseline()`` / ``desirability()`` /
            ``pareto()``, all of which only ever see the surviving subset.
    """

    results: List[Dict[str, Any]]
    workflow_set: "WorkflowSet"  # string: workflow_set imports this module
    metrics: Any
    errors: Dict[str, str] = field(default_factory=dict)

    def get_fit(self, wflow_id: str) -> Any:
        """Return the fitted object stored for ``wflow_id``.

        ``fit_global`` stores a ``WorkflowFit`` under ``"fit"``. Resample and
        tune runs store ``tune_results``. A nested row stores ``nested_fit``.
        ``"workflow_fit"`` is accepted as an alias of ``"fit"``.

        Raises
        ------
        KeyError
            If ``wflow_id`` is unknown, or the matching row has no fitted object.
        """
        matches = [row for row in self.results if row.get("wflow_id") == wflow_id]
        if not matches:
            known = [row.get("wflow_id") for row in self.results]
            raise KeyError(f"Workflow {wflow_id!r} not found. Available: {known}")
        for row in matches:
            for key in ("fit", "workflow_fit", "tune_results", "nested_fit"):
                fitted = row.get(key)
                if fitted is not None:
                    return fitted
        raise KeyError(
            f"Workflow {wflow_id!r} has no fitted object. " f"Result keys: {sorted(matches[0])}"
        )

    def collect_metrics(self, summarize: bool = True) -> pd.DataFrame:
        """
        Collect all metrics from all workflows.

        Args:
            summarize: If True, return mean and std across resamples.
                      If False, return raw metrics from each resample.

        Returns:
            DataFrame with metrics for all workflows

        Examples:
            >>> metrics_df = results.collect_metrics()
            >>> metrics_df.head()
        """
        if not self.results:
            if self.errors:
                error_lines = "\n".join(f"  - {wf_id}: {msg}" for wf_id, msg in self.errors.items())
                raise ValueError(
                    "No workflows produced results -- every workflow in this "
                    f"WorkflowSet failed to fit/tune:\n{error_lines}\n"
                    "See WorkflowSetResults.errors for the full {wflow_id: error} mapping."
                )
            raise ValueError(
                "No workflows produced results and no errors were recorded -- "
                "this WorkflowSet has no registered workflows to fit."
            )

        all_metrics = []

        for result in self.results:
            wf_id = result["wflow_id"]
            metrics_df = result["metrics"].copy()

            # Add workflow ID if not already present
            if "wflow_id" not in metrics_df.columns:
                metrics_df["wflow_id"] = wf_id

            all_metrics.append(metrics_df)

        combined = pd.concat(all_metrics, ignore_index=True)

        if summarize:
            # Convert value column to numeric
            combined["value"] = pd.to_numeric(combined["value"], errors="coerce")

            # F-023: For nested/global fits each workflow contributes one stats row
            # per metric PER GROUP. Aggregating only by (wflow_id, metric) would
            # otherwise leave the per-group rows un-collapsed in downstream raw
            # consumers and conflate the group count with the resample count.
            # When a 'group' column is present, aggregate across groups so that the
            # summary has exactly one row per workflow per metric and surface an
            # explicit n_groups count. Single-fit results (no 'group' column) keep
            # the original behaviour exactly.
            has_groups = "group" in combined.columns

            summary = (
                combined.groupby(["wflow_id", "metric"])["value"]
                .agg([("mean", "mean"), ("std", "std"), ("n", "count")])
                .reset_index()
            )

            if has_groups:
                n_groups = (
                    combined.groupby(["wflow_id", "metric"])["group"]
                    .nunique()
                    .reset_index(name="n_groups")
                )
                summary = summary.merge(n_groups, on=["wflow_id", "metric"], how="left")

            # Add workflow info
            summary = summary.merge(
                self.workflow_set.info[["wflow_id", "preprocessor", "model"]],
                on="wflow_id",
                how="left",
            )

            return summary
        else:
            return combined

    def collect_predictions(self) -> pd.DataFrame:
        """
        Collect all predictions from all workflows.

        Returns:
            DataFrame with predictions for all workflows
        """
        all_preds = []

        for result in self.results:
            wf_id = result["wflow_id"]
            tune_results = result["tune_results"]

            preds_df = tune_results.collect_predictions()
            preds_df["wflow_id"] = wf_id

            all_preds.append(preds_df)

        return pd.concat(all_preds, ignore_index=True)

    def rank_results(
        self,
        rank_metric: Optional[str] = None,
        metric: Optional[str] = None,
        metrics: Optional[Union[Dict[str, float], "MetricSet"]] = None,
        select_best: bool = False,
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Rank workflows by a single metric or by a weighted combination of metrics.

        Args:
            rank_metric: Metric name to rank by (e.g., "rmse") - deprecated, use 'metric' instead
            metric: Metric name to rank by (e.g., "rmse")
            metrics: Dict of metric_name -> weight for multi-metric weighted ranking,
                or a reusable :class:`MetricSet` built once and passed to multiple
                calls. Weights are auto-normalized to sum to 1.0. Each metric is
                min-max scaled to [0, 1]; lower-is-better metrics are inverted so
                that 1 = best. The composite score is the weighted sum. If
                provided, 'metric' is ignored.
            select_best: If True, return only the best workflow per model type
            n: Number of top workflows to return (if select_best=False)

        Returns:
            If metrics dict: DataFrame with [rank, wflow_id, preprocessor, model,
                composite_score, <metric>_mean columns...]
            If single metric: DataFrame with ranked workflows (wide format with
                metric-specific columns)

        Examples:
            >>> # Get top 5 workflows by RMSE
            >>> top5 = results.rank_results(metric="rmse", n=5)
            >>>
            >>> # Get best workflow for each model type
            >>> best = results.rank_results(metric="rmse", select_best=True)
            >>>
            >>> # Weighted multi-metric ranking
            >>> ranked = results.rank_results(
            ...     metrics={"rmse": 0.5, "mae": 0.3, "r_squared": 0.2},
            ...     n=10,
            ... )
        """
        # Multi-metric weighted ranking path
        if metrics is not None:
            metrics_df = self.collect_metrics(summarize=True)
            id_cols = ["wflow_id", "preprocessor", "model"]
            result = _weighted_rank(metrics_df, metrics, id_cols, value_col="mean")

            # Enrich with individual metric means for context
            pivot = metrics_df.pivot_table(
                index=id_cols, columns="metric", values="mean"
            ).reset_index()
            pivot.columns = [f"{c}_mean" if c not in id_cols else c for c in pivot.columns]
            result = result.merge(pivot, on=id_cols, how="left")

            if select_best:
                result = result.groupby("model").first().reset_index()
                result = result.sort_values("composite_score", ascending=False)
                result["rank"] = range(1, len(result) + 1)
            else:
                result = result.head(n)

            return result

        # Single-metric ranking path (backward compatible)
        if rank_metric is not None and metric is None:
            warnings.warn(
                "The 'rank_metric' parameter is deprecated. Use 'metric' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        if metric is not None:
            rank_metric = metric
        elif rank_metric is None:
            raise ValueError("Must provide 'metric', 'rank_metric', or 'metrics' parameter")

        # Get summarized metrics
        metrics_df = self.collect_metrics(summarize=True)

        # Pivot to wide format: one column per metric (rmse_mean, mae_mean, etc.)
        wide_metrics = metrics_df.pivot_table(
            index=["wflow_id", "preprocessor", "model"],
            columns="metric",
            values=["mean", "std", "n"],
        )

        # Flatten multi-level columns: (mean, rmse) -> rmse_mean
        wide_metrics.columns = [f"{m}_{stat}" for stat, m in wide_metrics.columns]
        wide_metrics = wide_metrics.reset_index()

        ascending = _is_lower_better(rank_metric)

        # Sort by the specified metric mean
        sort_col = f"{rank_metric}_mean"
        if sort_col not in wide_metrics.columns:
            available = [
                c.replace("_mean", "") for c in wide_metrics.columns if c.endswith("_mean")
            ]
            raise ValueError(
                f"Metric '{rank_metric}' not found in results. " f"Available metrics: {available}"
            )

        wide_metrics = wide_metrics.sort_values(sort_col, ascending=ascending)

        if select_best:
            # Get best workflow for each model type
            wide_metrics = wide_metrics.groupby("model").first().reset_index()
            wide_metrics = wide_metrics.sort_values(sort_col, ascending=ascending)
        else:
            # Get top n
            wide_metrics = wide_metrics.head(n)

        # Add rank column
        wide_metrics.insert(0, "rank", range(1, len(wide_metrics) + 1))

        return wide_metrics

    def promote(
        self,
        metric: Union[str, "MetricSet"],
        threshold: float,
        direction: str = "minimize",
    ) -> pd.DataFrame:
        """
        Filter workflows whose metric crosses a promotion threshold.

        A thin, real filter on top of :meth:`rank_results` — no metric
        aggregation logic is duplicated here. Mirrors a named "gating
        metric" workflow: instead of eyeballing a ranked table, keep only
        the workflows that actually clear a business-chosen bar (e.g.
        "only promote candidates with rmse < 1.2").

        Args:
            metric: Metric name to gate on (e.g. "rmse"), or a
                :class:`MetricSet` (its ``.primary`` metric is used).
            threshold: Cutoff value.
            direction: ``"minimize"`` (default) keeps workflows with
                ``metric < threshold``; ``"maximize"`` keeps workflows with
                ``metric > threshold``.

        Returns:
            Same row shape/columns as :meth:`rank_results`'s single-metric
            path — ``[rank, wflow_id, preprocessor, model, <metric>_mean,
            <metric>_std, <metric>_n, ...]`` — filtered to promoted
            workflows only, re-ranked ``1..k``. Zero-row DataFrame (same
            columns) if nothing clears the bar.

        Raises:
            ValueError: If ``direction`` is not ``"minimize"``/
                ``"maximize"``, or ``metric`` is not present in
                :meth:`collect_metrics`.

        Examples:
            >>> promoted = results.promote(metric="rmse", threshold=1.2)
            >>> promoted = results.promote(
            ...     metric="r_squared", threshold=0.6, direction="maximize"
            ... )
        """
        metric = _resolve_primary_metric(metric)
        if direction not in ("minimize", "maximize"):
            raise ValueError(
                f"promote(): direction must be 'minimize' or 'maximize'; got " f"{direction!r}."
            )

        ranked = self.rank_results(metric=metric, n=len(self.results))
        col = f"{metric}_mean"
        mask = ranked[col] < threshold if direction == "minimize" else ranked[col] > threshold
        promoted = ranked[mask].reset_index(drop=True)
        promoted["rank"] = range(1, len(promoted) + 1)
        return promoted

    def pct_improvement_over_baseline(
        self,
        metric: Union[str, "MetricSet"],
        baseline_wflow_id: str,
    ) -> pd.DataFrame:
        """
        Rank workflows by ``metric`` and add a ``<metric>_pct_improvement``
        column: each workflow's % improvement (positive) or regression
        (negative) on ``metric`` relative to one designated baseline
        workflow.

        For lower-is-better metrics (rmse, mae, ...)::

            pct = (baseline_value - candidate_value) / abs(baseline_value) * 100

        For higher-is-better metrics (r_squared, ...)::

            pct = (candidate_value - baseline_value) / abs(baseline_value) * 100

        Positive always means "better than baseline," regardless of the
        metric's own direction. The denominator uses ``abs(baseline_value)``
        so a negative baseline (e.g. ``r_squared`` on a poor baseline model)
        does not flip the sign of the percentage. The baseline workflow's
        own row is exactly ``0.0``.

        Args:
            metric: Metric name to compare (e.g. "rmse"), or a
                :class:`MetricSet` (its ``.primary`` metric is used).
            baseline_wflow_id: ``wflow_id`` of the baseline workflow every
                workflow (including itself) is compared against.

        Returns:
            Same row shape as :meth:`rank_results`'s single-metric path
            plus one added ``<metric>_pct_improvement`` column (percent,
            e.g. ``12.0`` = a 12% improvement over baseline).

        Raises:
            ValueError: If ``baseline_wflow_id`` is not among this result
                set's workflows, or the baseline's metric value is exactly
                0 (percent improvement is undefined).

        Examples:
            >>> ranked = results.pct_improvement_over_baseline(
            ...     metric="rmse", baseline_wflow_id="recipe1_naive_reg",
            ... )
            >>> ranked[["wflow_id", "rmse_mean", "rmse_pct_improvement"]]
        """
        metric = _resolve_primary_metric(metric)
        ranked = self.rank_results(metric=metric, n=len(self.results))
        col = f"{metric}_mean"

        if baseline_wflow_id not in ranked["wflow_id"].values:
            raise ValueError(
                f"pct_improvement_over_baseline(): baseline_wflow_id "
                f"{baseline_wflow_id!r} not found. Available: "
                f"{list(ranked['wflow_id'])}."
            )

        baseline_value = float(ranked.loc[ranked["wflow_id"] == baseline_wflow_id, col].iloc[0])
        if baseline_value == 0:
            raise ValueError(
                f"pct_improvement_over_baseline(): baseline value for "
                f"{metric!r} is 0; percent improvement is undefined."
            )

        if _is_lower_better(metric):
            pct = (baseline_value - ranked[col]) / abs(baseline_value) * 100.0
        else:
            pct = (ranked[col] - baseline_value) / abs(baseline_value) * 100.0

        ranked = ranked.copy()
        ranked[f"{metric}_pct_improvement"] = pct.values
        return ranked

    def desirability(
        self,
        targets: Dict[str, Dict[str, Any]],
        weights: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """
        Rank workflows by Derringer-Suich desirability against ABSOLUTE targets.

        Unlike :meth:`rank_results` (which min-max scales each metric *relative*
        to the observed range, so the worst workflow is always 0), desirability
        maps each metric onto an absolute 0-1 scale defined by domain thresholds.
        A metric value at or beyond the unacceptable bound scores 0; a value at
        or beyond the fully-acceptable bound scores 1; values in between ramp
        between them. The per-workflow scores are combined with a **geometric
        mean**, so any single metric scoring 0 (an unacceptable value) zeroes the
        whole overall desirability — the zero-tolerance property that makes the
        Derringer-Suich composite a hard gate rather than a soft average.

        Args:
            targets: Mapping of ``metric_name -> spec`` where ``spec`` is a dict
                with keys:

                - ``goal``: ``"minimize"`` or ``"maximize"`` (required).
                - ``low``: lower bound of the ramp (required).
                - ``high``: upper bound of the ramp (required).
                - ``exponent``: ramp shape ``s`` (optional, default ``1.0``).
                  ``s > 1`` is stricter near the acceptable end, ``s < 1`` is
                  more lenient.

                For ``goal="minimize"`` (e.g. rmse): ``d = 1`` when ``x <= low``,
                ``d = 0`` when ``x >= high``, ``d = ((high - x)/(high - low))**s``
                in between (so ``low`` is the excellent threshold and ``high`` is
                the unacceptable threshold).

                For ``goal="maximize"`` (e.g. r_squared): ``d = 0`` when
                ``x <= low``, ``d = 1`` when ``x >= high``,
                ``d = ((x - low)/(high - low))**s`` in between.

            weights: Optional ``metric_name -> weight`` mapping for a weighted
                geometric mean. Metrics absent from ``weights`` default to
                weight ``1.0``. Weights are normalized internally. If ``None``,
                all metrics in ``targets`` are weighted equally.

        Returns:
            DataFrame with one row per workflow, columns:
            ``[rank, wflow_id, preprocessor, model, desirability, d_<metric>...]``
            sorted by descending overall ``desirability``.

        Raises:
            ValueError: If ``targets`` is empty, a spec is missing required keys,
                a ``goal`` is invalid, ``low == high``, or none of the requested
                metrics are present in :meth:`collect_metrics`.

        Examples:
            >>> ranked = results.desirability(
            ...     targets={
            ...         "rmse": {"goal": "minimize", "low": 1.5, "high": 4.5, "exponent": 1.5},
            ...         "r_squared": {"goal": "maximize", "low": -0.5, "high": 0.7},
            ...     },
            ...     weights={"rmse": 0.7, "r_squared": 0.3},
            ... )
            >>> ranked.head()
        """
        if not targets:
            raise ValueError(
                "desirability() requires a non-empty 'targets' dict. "
                "Expected {metric: {'goal': 'minimize'|'maximize', 'low': float, "
                "'high': float, 'exponent': float}}."
            )

        metrics_df = self.collect_metrics(summarize=True)
        id_cols = ["wflow_id", "preprocessor", "model"]
        wide = metrics_df.pivot_table(index=id_cols, columns="metric", values="mean").reset_index()

        available = [c for c in wide.columns if c not in id_cols]
        missing = [m for m in targets if m not in available]
        present = [m for m in targets if m in available]
        if not present:
            raise ValueError(
                f"None of the requested desirability metrics {list(targets)} are "
                f"present in collect_metrics(). Available metrics: {available}."
            )
        if missing:
            warnings.warn(
                f"desirability(): metrics {missing} not found in results and were "
                f"skipped. Available metrics: {available}.",
                UserWarning,
                stacklevel=2,
            )

        result = wide[id_cols].copy()
        d_columns: List[str] = []
        used_weights: Dict[str, float] = {}

        for metric_name in present:
            spec = targets[metric_name]
            if not isinstance(spec, Mapping):
                raise ValueError(
                    f"desirability(): target for '{metric_name}' must be a dict "
                    f"with keys 'goal', 'low', 'high'; got {type(spec).__name__}."
                )
            goal = spec.get("goal")
            if goal not in ("minimize", "maximize"):
                raise ValueError(
                    f"desirability(): target['{metric_name}']['goal'] must be "
                    f"'minimize' or 'maximize'; got {goal!r}."
                )
            if "low" not in spec or "high" not in spec:
                raise ValueError(
                    f"desirability(): target['{metric_name}'] must include both "
                    f"'low' and 'high' bounds."
                )
            low = float(spec["low"])
            high = float(spec["high"])
            if high == low:
                raise ValueError(
                    f"desirability(): target['{metric_name}'] requires low != high "
                    f"(got low={low}, high={high})."
                )
            exponent = float(spec.get("exponent", 1.0))

            x = wide[metric_name].astype(float)
            d = self._derringer_desirability(x, goal, low, high, exponent)

            col = f"d_{metric_name}"
            result[col] = d.values
            d_columns.append(col)

            w = 1.0 if weights is None else float(weights.get(metric_name, 1.0))
            used_weights[metric_name] = w

        # Weighted geometric mean: any d == 0 collapses the product to 0.
        total_w = sum(used_weights.values())
        if total_w <= 0:
            raise ValueError(
                "desirability(): sum of weights must be positive; got " f"{used_weights}."
            )

        log_sum = pd.Series(0.0, index=result.index)
        zero_mask = pd.Series(False, index=result.index)
        for metric_name in present:
            d = result[f"d_{metric_name}"].astype(float)
            w = used_weights[metric_name]
            # A weight of 0 means the caller explicitly excluded this metric;
            # it must not veto the composite via the zero-tolerance gate,
            # matching the 0-contribution it already gets in log_sum below.
            if w > 0.0:
                zero_mask = zero_mask | (d <= 0.0)
            # Use clipped values only for the log of the non-zero part; the
            # zero_mask enforces the exact zero-tolerance afterwards.
            log_sum = log_sum + w * np.log(d.clip(lower=1e-12))

        overall = np.exp(log_sum / total_w)
        overall = overall.where(~zero_mask, 0.0)
        result["desirability"] = overall.values

        result = result.sort_values("desirability", ascending=False).reset_index(drop=True)
        result.insert(0, "rank", range(1, len(result) + 1))

        # Order columns: rank, ids, desirability, then per-metric d_ columns.
        ordered = ["rank"] + id_cols + ["desirability"] + d_columns
        return result[ordered]

    # Preserve WorkflowSetResults._derringer_desirability for dashboard
    # parity tests and in-tree lookups. The implementation lives in derringer.py.
    _derringer_desirability = staticmethod(_derringer_desirability)

    def pareto(
        self,
        metrics: Dict[str, str],
        return_all: bool = True,
    ) -> pd.DataFrame:
        """
        Compute the Pareto non-dominated set over the chosen metrics.

        Multi-objective model selection without collapsing the objectives into a
        single score. A workflow is *dominated* if some other workflow is at
        least as good on every chosen metric and strictly better on at least
        one; the *non-dominated* (Pareto-optimal) workflows are those for which
        no such dominator exists. Each workflow is assigned a ``pareto_rank``
        (0 = the non-dominated front, 1 = dominated only by front-0, ...) via the
        NSGA-II fast non-dominated sort.

        Reuses :func:`py_recipes.utils.nsga2.fast_non_dominated_sort` directly —
        the standalone module-level routine, so no NSGAII object (or the former
        dummy-lambda objective-function workaround) is needed.

        Args:
            metrics: Mapping of ``metric_name -> "minimize"|"maximize"``. At
                least one metric is required; the chosen metrics define the
                objective space. ``"maximize"`` metrics are internally negated so
                all objectives follow the minimize convention the sort expects.
            return_all: If True (default), return every workflow with its
                ``pareto_rank``. If False, return only the non-dominated front
                (``pareto_rank == 0``).

        Returns:
            DataFrame with columns
            ``[wflow_id, preprocessor, model, pareto_rank, <metric>...]`` sorted
            by ``(pareto_rank, <first minimize-metric value>)``. The raw
            (un-negated) metric means are included for readability.

        Raises:
            ValueError: If ``metrics`` is empty, a direction is invalid, or none
                of the requested metrics are present in :meth:`collect_metrics`.

        Examples:
            >>> front = results.pareto(
            ...     metrics={"rmse": "minimize", "r_squared": "maximize"},
            ...     return_all=False,
            ... )
            >>> front[front["pareto_rank"] == 0]
        """
        if not metrics:
            raise ValueError(
                "pareto() requires a non-empty 'metrics' dict, e.g. "
                "{'rmse': 'minimize', 'r_squared': 'maximize'}."
            )
        for name, direction in metrics.items():
            if direction not in ("minimize", "maximize"):
                raise ValueError(
                    f"pareto(): direction for '{name}' must be 'minimize' or "
                    f"'maximize'; got {direction!r}."
                )

        from py_recipes.utils.nsga2 import fast_non_dominated_sort

        metrics_df = self.collect_metrics(summarize=True)
        id_cols = ["wflow_id", "preprocessor", "model"]
        wide = metrics_df.pivot_table(index=id_cols, columns="metric", values="mean").reset_index()

        available = [c for c in wide.columns if c not in id_cols]
        present = [m for m in metrics if m in available]
        missing = [m for m in metrics if m not in available]
        if not present:
            raise ValueError(
                f"None of the requested pareto metrics {list(metrics)} are present "
                f"in collect_metrics(). Available metrics: {available}."
            )
        if missing:
            warnings.warn(
                f"pareto(): metrics {missing} not found in results and were "
                f"skipped. Available metrics: {available}.",
                UserWarning,
                stacklevel=2,
            )

        # Build objective matrix in minimize-everything convention.
        objective_cols = []
        first_minimize_col: Optional[str] = None
        nan_metrics: List[str] = []
        for metric_name in present:
            col = wide[metric_name].astype(float).values
            if np.isnan(col).any():
                nan_metrics.append(metric_name)
            if metrics[metric_name] == "maximize":
                col = -col
            else:
                if first_minimize_col is None:
                    first_minimize_col = metric_name
            # dominates() (py_recipes/utils/nsga2.py) compares raw floats with
            # <=/< ; under IEEE-754 semantics every such comparison involving
            # NaN is False, so a NaN objective can neither dominate nor be
            # dominated on that axis. Left unhandled, that silently exempts a
            # workflow with a missing metric from ever being demoted off the
            # non-dominated front, even when its other, well-defined metrics
            # are strictly worse than a fully-specified workflow's. Map NaN to
            # +inf (worst possible under this minimize-everything convention)
            # so such a workflow is correctly dominated by any workflow with a
            # real value here, and only ties with other NaN workflows on this
            # axis -- mirroring desirability()'s documented NaN -> 0
            # ("unacceptable/unknown") policy.
            col = np.where(np.isnan(col), np.inf, col)
            objective_cols.append(col)
        obj_matrix = np.column_stack(objective_cols)

        if nan_metrics:
            warnings.warn(
                f"pareto(): metrics {nan_metrics} contain NaN for one or more "
                "workflows; those workflows are treated as worst-possible "
                "(dominated) on the affected metric(s) rather than exempted "
                "from comparison on that axis.",
                UserWarning,
                stacklevel=2,
            )

        if obj_matrix.shape[1] >= 2:
            _, ranks = fast_non_dominated_sort(obj_matrix)
        else:
            # Single objective: rank by sorted order (0 = best), ties share rank.
            single = obj_matrix[:, 0]
            order = np.argsort(single, kind="mergesort")
            ranks = np.empty(len(single), dtype=int)
            current_rank = 0
            ranks[order[0]] = 0
            for k in range(1, len(order)):
                if single[order[k]] > single[order[k - 1]]:
                    current_rank = k
                ranks[order[k]] = current_rank

        result = wide[id_cols].copy()
        result["pareto_rank"] = ranks
        for metric_name in present:
            result[metric_name] = wide[metric_name].values

        sort_cols = ["pareto_rank"]
        if first_minimize_col is not None:
            sort_cols.append(first_minimize_col)
        elif present:
            # All metrics maximize: sort by the first (descending) within rank.
            result = result.sort_values(
                ["pareto_rank", present[0]], ascending=[True, False]
            ).reset_index(drop=True)
            if not return_all:
                result = result[result["pareto_rank"] == 0].reset_index(drop=True)
            return result

        result = result.sort_values(sort_cols).reset_index(drop=True)

        if not return_all:
            result = result[result["pareto_rank"] == 0].reset_index(drop=True)

        return result

    def autoplot(
        self, metric: Optional[str] = None, select_best: bool = False, top_n: int = 15
    ) -> plt.Figure:
        """
        Plot workflow comparison results.

        Args:
            metric: Metric to plot (if None, plots first metric)
            select_best: If True, show only best workflow per model
            top_n: Number of top workflows to show

        Returns:
            matplotlib Figure object

        Examples:
            >>> fig = results.autoplot("rmse", top_n=10)
            >>> plt.show()
        """
        # Get summarized metrics
        metrics_df = self.collect_metrics(summarize=True)

        # Determine metric to plot
        if metric is None:
            metric = metrics_df["metric"].iloc[0]

        # Filter for the specified metric
        metric_data = metrics_df[metrics_df["metric"] == metric].copy()

        # Determine ordering
        ascending = _is_lower_better(metric)

        metric_data = metric_data.sort_values("mean", ascending=ascending)

        if select_best:
            metric_data = metric_data.groupby("model").first().reset_index()
            metric_data = metric_data.sort_values("mean", ascending=ascending)
        else:
            metric_data = metric_data.head(top_n)

        # Create plot
        fig, ax = plt.subplots(figsize=(10, max(6, len(metric_data) * 0.4)))

        # Create bar plot with error bars
        x = np.arange(len(metric_data))
        bars = ax.barh(x, metric_data["mean"], xerr=metric_data["std"], capsize=5, alpha=0.7)

        # Color by model type
        model_types = metric_data["model"].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_types)))
        color_map = dict(zip(model_types, colors))

        for i, (idx, row) in enumerate(metric_data.iterrows()):
            bars[i].set_color(color_map[row["model"]])

        # Set labels
        ax.set_yticks(x)
        ax.set_yticklabels(metric_data["wflow_id"])
        ax.set_xlabel(f"{metric.upper()} (mean ± std)", fontsize=12)
        ax.set_title(f"Workflow Comparison: {metric.upper()}", fontsize=14)
        ax.invert_yaxis()  # Best at top
        ax.grid(axis="x", alpha=0.3)

        # Add legend
        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, fc=color_map[model]) for model in model_types
        ]
        ax.legend(legend_elements, model_types, title="Model Type", loc="best", frameon=True)

        plt.tight_layout()
        return fig
