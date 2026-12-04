"""
Tests for parallelized WorkflowSetNestedResults.evaluate().

The per-workflow evaluate() + extract_outputs() work is dispatched across
workflows via parallel_map (loky). Parallel execution must be byte-for-byte
equivalent to the prior sequential loop, and the default (n_jobs=None) must
remain sequential and backward compatible.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, rand_forest
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows import workflow
from py_workflowsets import WorkflowSet, WorkflowSetNestedResults


@pytest.fixture
def panel_split():
    """Deterministic panel data split into train/test per group."""
    np.random.seed(7)
    groups = ["A", "B", "C", "D"]
    n = 60
    train_parts, test_parts = [], []
    for gi, group in enumerate(groups):
        x1 = np.random.randn(n) + gi
        x2 = np.random.randn(n) * (gi + 1)
        y = (gi + 1) * x1 - 0.5 * x2 + np.random.randn(n) * 0.4
        df = pd.DataFrame({"group": group, "x1": x1, "x2": x2, "y": y})
        train_parts.append(df.iloc[:45])
        test_parts.append(df.iloc[45:])
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)
    return train, test


def _make_workflowset():
    """Multi-model, multi-formula set so there are several workflows to fan out."""
    return WorkflowSet.from_cross(
        formulas=["y ~ x1", "y ~ x1 + x2"],
        models=[
            linear_reg().set_engine("sklearn"),
            rand_forest(trees=30, mtry=1, min_n=5).set_mode("regression"),
        ],
    )


def _sorted_metrics(results, split="test"):
    df = results.collect_metrics(by_group=True, split=split)
    return df.sort_values(["wflow_id", "group", "metric"]).reset_index(drop=True)


class TestNestedEvaluateParallel:
    def test_parallel_matches_sequential(self, panel_split):
        """n_jobs=2 must yield identical test metrics to n_jobs=1."""
        train, test = panel_split

        # Two independent, deterministic fits of the same set.
        seq = _make_workflowset().fit_nested(train, group_col="group", n_jobs=1)
        par = _make_workflowset().fit_nested(train, group_col="group", n_jobs=1)

        seq = seq.evaluate(test, n_jobs=1)
        par = par.evaluate(test, n_jobs=2)

        seq_metrics = _sorted_metrics(seq)
        par_metrics = _sorted_metrics(par)

        # loky unpickle turns string labels (group, metric name) into pandas
        # StringDtype while the in-process path stays object. Cast only the
        # columns whose dtypes disagree that way so numeric columns stay checked.
        seq_metrics = seq_metrics.copy()
        par_metrics = par_metrics.copy()
        for col in seq_metrics.columns.intersection(par_metrics.columns):
            left_is_str = pd.api.types.is_string_dtype(seq_metrics[col])
            right_is_str = pd.api.types.is_string_dtype(par_metrics[col])
            if seq_metrics[col].dtype != par_metrics[col].dtype and (left_is_str or right_is_str):
                seq_metrics[col] = seq_metrics[col].astype(str)
                par_metrics[col] = par_metrics[col].astype(str)

        pd.testing.assert_frame_equal(
            seq_metrics, par_metrics, check_exact=False, rtol=1e-9, atol=1e-9
        )

    def test_default_is_sequential_and_backward_compatible(self, panel_split):
        """evaluate(test_data) with no n_jobs still evaluates every workflow."""
        train, test = panel_split
        results = _make_workflowset().fit_nested(train, group_col="group", n_jobs=1)

        returned = results.evaluate(test)  # no n_jobs -> sequential

        # Returns self for chaining.
        assert returned is results
        # Every fitted workflow now has test-split metrics.
        test_metrics = results.collect_metrics(by_group=True, split="test")
        assert len(test_metrics) > 0
        assert (test_metrics["split"] == "test").all()

    def test_evaluate_with_no_fitted_workflows_is_noop(self):
        """evaluate() returns self cleanly when there is nothing to evaluate."""
        empty = WorkflowSetNestedResults(
            results=[{"wflow_id": "w1", "nested_fit": None}],
            workflow_set=_make_workflowset(),
            group_col="group",
        )
        out = empty.evaluate(pd.DataFrame({"group": ["A"], "x1": [1.0], "y": [1.0]}), n_jobs=2)
        assert out is empty

    def test_failed_workflow_is_skipped_not_raised(self, panel_split):
        """A workflow whose evaluation raises keeps its prior results."""
        train, test = panel_split
        results = _make_workflowset().fit_nested(train, group_col="group", n_jobs=1)

        # Corrupt the test data for one workflow path by dropping a needed column
        # only after fit; evaluate should warn-and-skip, not crash the batch.
        bad_test = test.drop(columns=["x1"])
        # Should not raise even though every workflow needs x1.
        returned = results.evaluate(bad_test, n_jobs=2, suppress_warnings=True)
        assert returned is results
