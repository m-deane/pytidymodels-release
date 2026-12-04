"""
Tests for WorkflowSet parallel fitting (Theme-E)

Verifies that fit_nested() and fit_global() with n_jobs>1 produce
equivalent results to sequential execution.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, decision_tree
from py_workflowsets import WorkflowSet

pytestmark = pytest.mark.slow


@pytest.fixture
def grouped_data():
    """Panel data with 3 groups."""
    rng = np.random.RandomState(42)
    frames = []
    for group in ["A", "B", "C"]:
        n = 60
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 5, n)
        y = 3 * x1 + 2 * x2 + rng.normal(0, 1, n)
        df = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "group": group,
                "y": y,
                "x1": x1,
                "x2": x2,
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def wf_set():
    """Simple WorkflowSet with 2 models."""
    return WorkflowSet.from_cross(
        formulas=["y ~ x1 + x2"],
        models=[linear_reg(), decision_tree(tree_depth=3)],
    )


class TestFitNestedParallel:
    """Tests for WorkflowSet.fit_nested() with n_jobs."""

    def test_sequential_matches_parallel_metrics(self, wf_set, grouped_data):
        """Sequential and parallel fit_nested produce equivalent metrics."""
        seq = wf_set.fit_nested(grouped_data, group_col="group", n_jobs=1)
        par = wf_set.fit_nested(grouped_data, group_col="group", n_jobs=2)

        seq_metrics = seq.collect_metrics()
        par_metrics = par.collect_metrics()

        assert len(seq_metrics) == len(par_metrics)

        value_col = "mean" if "mean" in seq_metrics.columns else "value"
        key_metric = "rmse"
        seq_rmse = (
            seq_metrics[seq_metrics["metric"] == key_metric]
            .sort_values(["wflow_id", "group"])
            .reset_index(drop=True)
        )
        par_rmse = (
            par_metrics[par_metrics["metric"] == key_metric]
            .sort_values(["wflow_id", "group"])
            .reset_index(drop=True)
        )

        assert len(seq_rmse) == len(par_rmse)
        np.testing.assert_allclose(
            seq_rmse[value_col].astype(float).values,
            par_rmse[value_col].astype(float).values,
            rtol=1e-6,
            err_msg="Parallel fit_nested RMSE diverges from sequential",
        )

    def test_parallel_produces_all_workflows(self, wf_set, grouped_data):
        """Parallel fit_nested should produce results for all workflows."""
        result = wf_set.fit_nested(grouped_data, group_col="group", n_jobs=2)
        metrics = result.collect_metrics()
        wflow_ids = metrics["wflow_id"].unique()
        assert len(wflow_ids) == len(wf_set.workflows)


class TestFitGlobalParallel:
    """Tests for WorkflowSet.fit_global() with n_jobs."""

    def test_sequential_matches_parallel_metrics(self, wf_set, grouped_data):
        """Sequential and parallel fit_global produce equivalent metrics."""
        seq = wf_set.fit_global(grouped_data, group_col="group", n_jobs=1)
        par = wf_set.fit_global(grouped_data, group_col="group", n_jobs=2)

        seq_metrics = seq.collect_metrics()
        par_metrics = par.collect_metrics()

        assert len(seq_metrics) == len(par_metrics)

        seq_sorted = seq_metrics.sort_values(["wflow_id", "metric"]).reset_index(drop=True)
        par_sorted = par_metrics.sort_values(["wflow_id", "metric"]).reset_index(drop=True)

        for col in ["wflow_id", "metric"]:
            assert list(seq_sorted[col]) == list(par_sorted[col])

        value_col = "mean" if "mean" in seq_sorted.columns else "value"
        np.testing.assert_allclose(
            seq_sorted[value_col].values,
            par_sorted[value_col].values,
            rtol=1e-6,
            err_msg="Parallel fit_global metrics diverge from sequential",
        )

    def test_parallel_produces_all_workflows(self, wf_set, grouped_data):
        """Parallel fit_global should produce results for all workflows."""
        result = wf_set.fit_global(grouped_data, group_col="group", n_jobs=2)
        metrics = result.collect_metrics()
        wflow_ids = metrics["wflow_id"].unique()
        assert len(wflow_ids) == len(wf_set.workflows)


class TestFitResamplesParallelEquivalence:
    """Verify fit_resamples parallel equivalence (existing but untested)."""

    def test_sequential_matches_parallel(self, grouped_data):
        """fit_resamples sequential == parallel."""
        from py_rsample import vfold_cv
        from py_yardstick import metric_set, rmse, mae

        wf_set = WorkflowSet.from_cross(
            formulas=["y ~ x1 + x2"],
            models=[linear_reg()],
        )
        folds = vfold_cv(grouped_data, v=3)
        metrics = metric_set(rmse, mae)

        seq = wf_set.fit_resamples(folds, metrics=metrics, n_jobs=1)
        par = wf_set.fit_resamples(folds, metrics=metrics, n_jobs=2)

        seq_m = seq.collect_metrics().sort_values(["wflow_id", "metric"]).reset_index(drop=True)
        par_m = par.collect_metrics().sort_values(["wflow_id", "metric"]).reset_index(drop=True)

        value_col = "mean" if "mean" in seq_m.columns else "value"
        np.testing.assert_allclose(
            seq_m[value_col].values,
            par_m[value_col].values,
            rtol=1e-6,
        )
