"""Regression tests: WorkflowSet.tune_random()/tune_race_anova()/
tune_race_win_loss()/tune_sim_anneal()/tune_genetic() and their
workflow_map() dispatch.

Before this fix, WorkflowSet had methods only for tune_grid and tune_bayes;
the other 5 py_tune tuning methods had no WorkflowSet-level equivalent at
all, and workflow_map() raised ValueError("Unknown function") for them.
This mirrors tune_bayes()'s structure (per-workflow parallel_map fan-out,
per-workflow param_info dict support, resilient try/except per workflow)
for the remaining 5 methods.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_parsnip import decision_tree
from py_rsample import vfold_cv
from py_tune import RaceControl, SimAnnealControl, GeneticControl


def _regression_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    return df


def _wf_set():
    model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    return WorkflowSet.from_cross(["y ~ x1 + x2", "y ~ x1"], [model])


PARAM_INFO = {"tree_depth": {"range": (2, 10), "type": "int"}}


class TestTuneRandomWorkflowSet:
    def test_method_returns_results_for_both_workflows(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        results = wf_set.tune_random(resamples=folds, param_info=PARAM_INFO, size=3, n_jobs=1)
        metrics = results.collect_metrics()
        assert metrics["wflow_id"].nunique() == 2

    def test_workflow_map_dispatch(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        results = wf_set.workflow_map(
            "tune_random", resamples=folds, param_info=PARAM_INFO, size=3, n_jobs=1
        )
        assert not results.collect_metrics().empty


class TestTuneRaceAnovaWorkflowSet:
    def test_method_returns_results_for_both_workflows(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = RaceControl(burn_in=1)
        results = wf_set.tune_race_anova(
            resamples=folds, grid=3, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        metrics = results.collect_metrics()
        assert metrics["wflow_id"].nunique() == 2

    def test_per_workflow_grid_and_param_info(self):
        """A dict keyed by wflow_id gives each workflow its own grid/search
        space, mirroring tune_grid's per-workflow grid dict support."""
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = RaceControl(burn_in=1)
        wflow_ids = list(wf_set.workflows.keys())

        per_workflow_grid = {
            wflow_ids[0]: pd.DataFrame(
                {"tree_depth": [2, 3], ".config": ["config_001", "config_002"]}
            ),
            wflow_ids[1]: pd.DataFrame(
                {"tree_depth": [5, 6], ".config": ["config_001", "config_002"]}
            ),
        }
        per_workflow_param_info = {
            wflow_ids[0]: {"tree_depth": {"range": (2, 3), "type": "int"}},
            wflow_ids[1]: {"tree_depth": {"range": (5, 6), "type": "int"}},
        }

        results = wf_set.tune_race_anova(
            resamples=folds,
            grid=per_workflow_grid,
            param_info=per_workflow_param_info,
            control=ctrl,
            n_jobs=1,
        )
        metrics = results.collect_metrics()
        assert set(metrics["wflow_id"].unique()) == set(wflow_ids)

    def test_workflow_map_dispatch(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = RaceControl(burn_in=1)
        results = wf_set.workflow_map(
            "tune_race_anova",
            resamples=folds,
            grid=3,
            param_info=PARAM_INFO,
            control=ctrl,
            n_jobs=1,
        )
        assert not results.collect_metrics().empty


class TestTuneRaceWinLossWorkflowSet:
    def test_method_returns_results_for_both_workflows(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = RaceControl(burn_in=1)
        results = wf_set.tune_race_win_loss(
            resamples=folds, grid=3, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        metrics = results.collect_metrics()
        assert metrics["wflow_id"].nunique() == 2

    def test_workflow_map_dispatch(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = RaceControl(burn_in=1)
        results = wf_set.workflow_map(
            "tune_race_win_loss",
            resamples=folds,
            grid=3,
            param_info=PARAM_INFO,
            control=ctrl,
            n_jobs=1,
        )
        assert not results.collect_metrics().empty


class TestTuneSimAnnealWorkflowSet:
    def test_method_returns_results_for_both_workflows(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = SimAnnealControl(max_iter=3)
        results = wf_set.tune_sim_anneal(
            resamples=folds, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        metrics = results.collect_metrics()
        assert metrics["wflow_id"].nunique() == 2

    def test_workflow_map_dispatch(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = SimAnnealControl(max_iter=3)
        results = wf_set.workflow_map(
            "tune_sim_anneal", resamples=folds, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        assert not results.collect_metrics().empty


class TestTuneGeneticWorkflowSet:
    def test_method_returns_results_for_both_workflows(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = GeneticControl(population_size=4, n_generations=2)
        results = wf_set.tune_genetic(
            resamples=folds, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        metrics = results.collect_metrics()
        assert metrics["wflow_id"].nunique() == 2

    def test_workflow_map_dispatch(self):
        wf_set = _wf_set()
        folds = vfold_cv(_regression_data(), v=3)
        ctrl = GeneticControl(population_size=4, n_generations=2)
        results = wf_set.workflow_map(
            "tune_genetic", resamples=folds, param_info=PARAM_INFO, control=ctrl, n_jobs=1
        )
        assert not results.collect_metrics().empty


def test_bad_workflow_does_not_crash_the_set():
    """Mirrors W6 (tune_grid)/tune_bayes's resilience: a workflow that fails
    during tuning must not take down the whole WorkflowSet."""
    from py_workflows import workflow

    good_model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [good_model])

    bad_wf = workflow().add_formula("y ~ does_not_exist").add_model(good_model)
    wf_set.workflows["bad_wflow"] = bad_wf

    folds = vfold_cv(_regression_data(), v=3)
    results = wf_set.tune_random(resamples=folds, param_info=PARAM_INFO, size=2, n_jobs=1)
    metrics = results.collect_metrics()
    assert "bad_wflow" not in set(metrics["wflow_id"].unique())
    assert not metrics.empty


def test_empty_per_workflow_param_info_drops_that_workflow_only():
    """Regression for the react-dashboard executor's tuning-loop refactor
    (workflow_executor.py): a per-workflow param_info dict built for a
    multi-model-type WorkflowSet gives an empty dict `{}` to a workflow with
    no tunable params of its own (rather than omitting it, since a dict
    missing a wflow_id key would fall back to the whole shared param_info --
    see _per_workflow_dict). tune_random must raise ValueError for that one
    workflow's empty param_info, get caught by _tune_workflows_parallel, and
    drop only that workflow -- not the others."""
    from py_workflows import workflow
    from py_parsnip import linear_reg

    tree_model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    linear_model = linear_reg().set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [tree_model, linear_model])
    wflow_ids = list(wf_set.workflows.keys())
    tree_id = next(w for w in wflow_ids if "decision_tree" in w)
    linear_id = next(w for w in wflow_ids if "linear_reg" in w)

    per_workflow_param_info = {tree_id: PARAM_INFO, linear_id: {}}

    folds = vfold_cv(_regression_data(), v=3)
    results = wf_set.tune_random(
        resamples=folds, param_info=per_workflow_param_info, size=3, n_jobs=1
    )
    result_wflow_ids = {r["wflow_id"] for r in results.results}
    assert result_wflow_ids == {tree_id}
    metrics = results.collect_metrics()
    assert not metrics.empty
