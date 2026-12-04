"""
Regression tests for WorkflowSetResults.errors.

Bug: WorkflowSetResults carried no failure/errors record -- a workflow that
fails to fit/tune was silently dropped from `results` with no trace anywhere
on the returned object. Every downstream method (collect_metrics,
rank_results, promote, pct_improvement_over_baseline, desirability, pareto)
then operated on the silently-reduced surviving subset and produced a
completely well-formed, plausible "best workflow" table with no indication
any workflow was ever dropped. When ALL workflows failed, `results=[]` made
`collect_metrics()` crash with an opaque `ValueError: No objects to
concatenate` from a bare `pd.concat([])`, carrying no hint that the real
cause was N workflow fitting failures.

Fix: `WorkflowSetResults` now carries an `errors: Dict[str, str]` field
(mirroring `BacktestResults.errors`), populated at every construction site
(`fit_resamples`, `tune_grid`, `tune_bayes`, `_tune_workflows_parallel`
-- shared by `tune_random`/`tune_race_anova`/`tune_race_win_loss`/
`tune_sim_anneal`/`tune_genetic` -- and `fit_global`) regardless of
`suppress_warnings`. `collect_metrics()` also now raises an actionable
`ValueError` that surfaces `self.errors` when every workflow failed, instead
of the opaque pandas concat error.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_workflowsets.workflowset import WorkflowSetResults
from py_workflows import workflow
from py_parsnip import linear_reg, decision_tree
from py_rsample import vfold_cv
from py_tune import tune
from py_yardstick import metric_set, rmse, mae, r_squared


@pytest.fixture
def mixed_data():
    rng = np.random.RandomState(42)
    n = 100
    X = rng.randn(n, 3)
    y = 2 * X[:, 0] + 3 * X[:, 1] - X[:, 2] + rng.randn(n) * 0.5
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    df["y"] = y
    df["grp"] = np.where(np.arange(n) < n // 2, "A", "B")
    return df


@pytest.fixture
def good_and_bad_workflow_set():
    wf_good = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    # References a column that does not exist in the data -- guaranteed
    # per-workflow failure at fit time.
    wf_bad = workflow().add_formula("y ~ x1 + does_not_exist").add_model(linear_reg())
    return WorkflowSet.from_workflows([wf_good, wf_bad], ids=["good", "bad"])


class TestWorkflowSetResultsErrorsField:
    """WorkflowSetResults exposes an errors dict by default."""

    def test_default_errors_is_empty_dict(self):
        results = WorkflowSetResults(results=[], workflow_set=None, metrics=None)
        assert results.errors == {}

    def test_errors_field_accepts_explicit_dict(self):
        results = WorkflowSetResults(
            results=[], workflow_set=None, metrics=None, errors={"bad": "boom"}
        )
        assert results.errors == {"bad": "boom"}


class TestFitResamplesErrorTracking(object):
    def test_failed_workflow_recorded_in_errors_not_silently_dropped(
        self, good_and_bad_workflow_set, mixed_data
    ):
        folds = vfold_cv(mixed_data, v=3)
        results = good_and_bad_workflow_set.fit_resamples(
            folds, metrics=metric_set(rmse, mae, r_squared), suppress_warnings=True
        )

        # The failing workflow must never be silently dropped with no trace:
        # it should show up in `errors`, even with suppress_warnings=True.
        assert "bad" in results.errors
        assert "bad" in results.errors["bad"]

        # The surviving workflow is still present and usable.
        assert [r["wflow_id"] for r in results.results] == ["good"]
        ranked = results.rank_results(metric="rmse")
        assert set(ranked["wflow_id"]) == {"good"}

    def test_suppress_warnings_still_populates_errors(
        self, good_and_bad_workflow_set, mixed_data, capsys
    ):
        folds = vfold_cv(mixed_data, v=3)
        results = good_and_bad_workflow_set.fit_resamples(
            folds, metrics=metric_set(rmse, mae, r_squared), suppress_warnings=True
        )

        captured = capsys.readouterr()
        # Printing is suppressed...
        assert "bad" not in captured.out
        # ...but the error is not lost: it is still recorded on the object.
        assert "bad" in results.errors

    def test_all_workflows_failing_raises_actionable_error(self, mixed_data):
        wf_bad1 = workflow().add_formula("y ~ does_not_exist").add_model(linear_reg())
        wf_bad2 = workflow().add_formula("y ~ also_missing").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf_bad1, wf_bad2], ids=["bad1", "bad2"])

        folds = vfold_cv(mixed_data, v=3)
        results = wf_set.fit_resamples(
            folds, metrics=metric_set(rmse, mae, r_squared), suppress_warnings=True
        )

        assert results.results == []
        assert set(results.errors.keys()) == {"bad1", "bad2"}

        # Previously this raised a bare, opaque
        # "ValueError: No objects to concatenate" from pd.concat([]).
        with pytest.raises(ValueError) as excinfo:
            results.collect_metrics()

        message = str(excinfo.value)
        assert "bad1" in message
        assert "bad2" in message
        assert "No objects to concatenate" not in message


class TestTuneGridErrorTracking:
    def test_failed_workflow_recorded_in_tune_grid_errors(self, mixed_data, monkeypatch):
        import py_tune
        import py_tune.tune_grid  # noqa: F401  # shim import must not hide the function

        assert callable(py_tune.tune_grid)

        wf_good = workflow().add_formula("y ~ x1 + x2").add_model(decision_tree(tree_depth=tune()))
        wf_bad = workflow().add_formula("y ~ x1 + x2").add_model(decision_tree(tree_depth=tune()))
        wf_set = WorkflowSet.from_workflows([wf_good, wf_bad], ids=["good", "bad"])

        real_tune_grid = py_tune.tune_grid

        def selectively_flaky_tune_grid(wf, *args, **kwargs):
            # Simulate a per-workflow fitting exception for "bad" only -- exactly
            # the kind of failure tune_grid()'s per-workflow try/except is meant
            # to catch and (now) record on WorkflowSetResults.errors instead of
            # silently dropping the workflow with no trace.
            if wf is wf_bad:
                raise RuntimeError("simulated tune_grid failure for 'bad'")
            return real_tune_grid(wf, *args, **kwargs)

        monkeypatch.setattr(py_tune, "tune_grid", selectively_flaky_tune_grid)

        folds = vfold_cv(mixed_data, v=3)
        grid = pd.DataFrame({"tree_depth": [2, 3]})
        results = wf_set.tune_grid(folds, grid=grid, metrics=metric_set(rmse, mae, r_squared))

        assert "bad" in results.errors
        assert "simulated tune_grid failure" in results.errors["bad"]
        assert [r["wflow_id"] for r in results.results] == ["good"]


class TestFitGlobalErrorTracking:
    def test_failed_workflow_recorded_in_fit_global_errors(self, mixed_data):
        wf_good = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        wf_bad = workflow().add_formula("y ~ x1 + does_not_exist").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf_good, wf_bad], ids=["good", "bad"])

        results = wf_set.fit_global(mixed_data, group_col="grp", suppress_warnings=True)

        assert "bad" in results.errors
        good_result = [r for r in results.results if r["wflow_id"] == "good"][0]
        assert good_result["fit"] is not None
