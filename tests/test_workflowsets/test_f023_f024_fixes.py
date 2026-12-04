"""
Tests for two surgical fixes in py_workflowsets/workflowset.py:

F-023: WorkflowSetResults.collect_metrics aggregation for nested/global fits.
    When each workflow contributes one stats row per metric PER GROUP, the
    summarized collect_metrics must return exactly one row per workflow per
    metric (no duplicate per-group rows) and surface an explicit ``n_groups``
    count. Single-fit results (no 'group' column) must be unchanged.

F-024: WorkflowSetNestedResults.extract_outputs coefficient-schema
    normalization. sklearn engines emit 'variable'/'coefficient' while PyMC
    engines emit 'term'/'estimate'. Concatenating without normalizing leaves
    two half-NaN columns and downstream coefs['variable'] silently drops the
    Bayesian rows. After the fix the concatenated frame has a single
    'variable' column with no NaN gaps and no dropped rows.

These tests construct the result inputs directly and call the methods on the
dataclasses (no slow real nested/PyMC fits), mirroring the style of
tests/test_workflowsets/test_rank_results.py which also constructs frames
directly.
"""

import pytest
import pandas as pd
import numpy as np

from py_workflowsets.workflowset import (
    WorkflowSet,
    WorkflowSetResults,
    WorkflowSetNestedResults,
)


def _make_workflow_set(wflow_ids):
    """Build a minimal WorkflowSet whose .info has the required columns."""
    info = pd.DataFrame(
        {
            "wflow_id": wflow_ids,
            "preprocessor": ["formula"] * len(wflow_ids),
            "model": ["linear_reg"] * len(wflow_ids),
        }
    )
    # workflows dict is not exercised by collect_metrics/extract_outputs paths.
    return WorkflowSet(workflows={wid: None for wid in wflow_ids}, info=info)


# ============================================================
# F-023: per-group aggregation in WorkflowSetResults.collect_metrics
# ============================================================


class TestF023GroupAggregation:
    def _grouped_results(self):
        """Two workflows, each with one metric row per (metric, group)."""
        groups = ["A", "B", "C"]

        def wf_metrics(rmse_vals):
            rows = []
            for g, r in zip(groups, rmse_vals):
                rows.append({"metric": "rmse", "value": r, "group": g})
            return pd.DataFrame(rows)

        results = [
            {"wflow_id": "wf_A", "metrics": wf_metrics([1.0, 2.0, 3.0])},
            {"wflow_id": "wf_B", "metrics": wf_metrics([0.5, 0.5, 0.5])},
        ]
        ws = _make_workflow_set(["wf_A", "wf_B"])
        return WorkflowSetResults(results=results, workflow_set=ws, metrics=None)

    def test_one_row_per_workflow_per_metric(self):
        """Grouped fit: summary has exactly one row per (wflow_id, metric)."""
        res = self._grouped_results()
        summary = res.collect_metrics(summarize=True)

        # 2 workflows * 1 metric = 2 rows (NOT 6 per-group rows)
        assert len(summary) == 2
        counts = summary.groupby(["wflow_id", "metric"]).size()
        assert (counts == 1).all()

    def test_means_aggregated_across_groups(self):
        res = self._grouped_results()
        summary = res.collect_metrics(summarize=True)

        wf_a = summary[summary["wflow_id"] == "wf_A"].iloc[0]
        wf_b = summary[summary["wflow_id"] == "wf_B"].iloc[0]
        assert wf_a["mean"] == pytest.approx(2.0)  # mean(1,2,3)
        assert wf_b["mean"] == pytest.approx(0.5)

    def test_n_groups_column_present_and_correct(self):
        res = self._grouped_results()
        summary = res.collect_metrics(summarize=True)
        assert "n_groups" in summary.columns
        assert (summary["n_groups"] == 3).all()

    def test_rank_results_no_duplicate_rows(self):
        """rank_results must produce one ranked row per workflow."""
        res = self._grouped_results()
        ranked = res.rank_results(metric="rmse")
        # One row per workflow, no per-group duplication.
        assert len(ranked) == 2
        assert ranked["wflow_id"].nunique() == 2
        # wf_B (mean 0.5) ranks ahead of wf_A (mean 2.0) for rmse (lower better).
        assert ranked.iloc[0]["wflow_id"] == "wf_B"


class TestF023SingleFitUnchanged:
    """Single-fit (no group column) behavior must be preserved exactly."""

    def _single_results(self):
        # Resample-style rows: multiple value rows per metric, no group col.
        wf_a = pd.DataFrame(
            {
                "metric": ["rmse", "rmse", "mae", "mae"],
                "value": [1.0, 3.0, 0.5, 1.5],
            }
        )
        wf_b = pd.DataFrame(
            {
                "metric": ["rmse", "rmse", "mae", "mae"],
                "value": [0.5, 0.5, 0.2, 0.2],
            }
        )
        results = [
            {"wflow_id": "wf_A", "metrics": wf_a},
            {"wflow_id": "wf_B", "metrics": wf_b},
        ]
        ws = _make_workflow_set(["wf_A", "wf_B"])
        return WorkflowSetResults(results=results, workflow_set=ws, metrics=None)

    def test_no_n_groups_column_when_ungrouped(self):
        res = self._single_results()
        summary = res.collect_metrics(summarize=True)
        assert "n_groups" not in summary.columns

    def test_columns_match_legacy_schema(self):
        res = self._single_results()
        summary = res.collect_metrics(summarize=True)
        # Original schema: wflow_id, metric, mean, std, n, preprocessor, model
        expected = {"wflow_id", "metric", "mean", "std", "n", "preprocessor", "model"}
        assert set(summary.columns) == expected

    def test_n_reflects_resample_count(self):
        res = self._single_results()
        summary = res.collect_metrics(summarize=True)
        # 2 resample rows per (wflow, metric)
        assert (summary["n"] == 2).all()
        # 2 workflows * 2 metrics = 4 rows
        assert len(summary) == 4


# ============================================================
# F-024: coefficient schema normalization in extract_outputs
# ============================================================


class TestF024CoefficientNormalization:
    def _mixed_results(self):
        """One sklearn-style coef frame, one PyMC-style coef frame."""
        sklearn_coefs = pd.DataFrame(
            {
                "variable": ["intercept", "x1"],
                "coefficient": [1.0, 2.5],
                "std_error": [0.1, 0.2],
                "lower_ci": [0.8, 2.1],
                "upper_ci": [1.2, 2.9],
                "group": ["A", "A"],
            }
        )
        pymc_coefs = pd.DataFrame(
            {
                "term": ["intercept", "x1"],
                "estimate": [0.9, 2.4],
                "std_error": [0.15, 0.25],
                "lower_ci": [0.6, 1.9],
                "upper_ci": [1.2, 2.9],
                "group": ["B", "B"],
            }
        )
        results = [
            {"wflow_id": "wf_sklearn", "coefs": sklearn_coefs, "outputs": None, "stats": None},
            {"wflow_id": "wf_pymc", "coefs": pymc_coefs, "outputs": None, "stats": None},
        ]
        ws = _make_workflow_set(["wf_sklearn", "wf_pymc"])
        return WorkflowSetNestedResults(results=results, workflow_set=ws, group_col="group")

    def test_single_variable_column_no_nan(self):
        res = self._mixed_results()
        _, coefs, _ = res.extract_outputs()

        # Single normalized schema: 'variable' exists, 'term' does not.
        assert "variable" in coefs.columns
        assert "term" not in coefs.columns
        assert "coefficient" in coefs.columns
        assert "estimate" not in coefs.columns

        # No NaN gaps in the normalized columns.
        assert coefs["variable"].notna().all()
        assert coefs["coefficient"].notna().all()

    def test_no_rows_dropped_when_filtering_on_variable(self):
        res = self._mixed_results()
        _, coefs, _ = res.extract_outputs()

        # All 4 rows (2 sklearn + 2 pymc) survive; Bayesian rows not dropped.
        assert len(coefs) == 4
        filtered = coefs[coefs["variable"].notna()]
        assert len(filtered) == 4
        # Both workflows represented.
        assert set(coefs["wflow_id"]) == {"wf_sklearn", "wf_pymc"}

    def test_shared_ci_columns_preserved(self):
        res = self._mixed_results()
        _, coefs, _ = res.extract_outputs()
        for col in ("std_error", "lower_ci", "upper_ci"):
            assert col in coefs.columns
            assert coefs[col].notna().all()

    def test_all_sklearn_unchanged(self):
        """Pure sklearn frames already on the contract are passed through."""
        sklearn_coefs = pd.DataFrame(
            {
                "variable": ["intercept", "x1"],
                "coefficient": [1.0, 2.5],
                "group": ["A", "A"],
            }
        )
        results = [
            {"wflow_id": "wf1", "coefs": sklearn_coefs.copy(), "outputs": None, "stats": None},
        ]
        ws = _make_workflow_set(["wf1"])
        res = WorkflowSetNestedResults(results=results, workflow_set=ws, group_col="group")
        _, coefs, _ = res.extract_outputs()
        assert "variable" in coefs.columns
        assert "term" not in coefs.columns
        assert len(coefs) == 2
