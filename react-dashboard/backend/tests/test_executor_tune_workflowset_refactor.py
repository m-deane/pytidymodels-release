"""
Regression: workflow_executor.py's tune_random/tune_bayes/tune_race_anova/
tune_race_win_loss/tune_sim_anneal/tune_genetic branches now call the
py_workflowsets.WorkflowSet.tune_X() methods (added in an earlier fix, see
tests/test_workflowsets/test_remaining_tune_methods_workflowset.py) instead
of hand-rolling their own sequential per-workflow loop + wrapping results in
_TuneResultsCollection. This gains real outer-level parallel_map parallelism
across workflows (previously only tune_grid had it, via wf_set.tune_grid()
being available -- the other 5 methods looped with n_jobs applied only to
the *inner* per-workflow call).

The one behavior-preserving contract this refactor must not break: the
BE-1 "finalize tuned workflows with best hyperparameters" step
(WorkflowExecutor._finalize_tuned_workflows) gates on
``isinstance(cv_results_data, (_TuneResultsCollection, WorkflowSetResults))``
-- before this fix it only recognized _TuneResultsCollection, so a
cv_results_data produced by wf_set.tune_random() etc. (a WorkflowSetResults)
would have silently skipped finalization and left the dashboard showing an
UNTUNED fit even though tuning "succeeded".
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from py_workflowsets import WorkflowSet, WorkflowSetResults  # noqa: E402
from py_parsnip import decision_tree  # noqa: E402
from py_rsample import vfold_cv  # noqa: E402

from services.workflow_executor import WorkflowExecutor, _TuneResultsCollection  # noqa: E402


def _regression_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    return df


def _executor_stub() -> WorkflowExecutor:
    executor = WorkflowExecutor.__new__(WorkflowExecutor)
    executor.config = {"column_roles": {"target": "y"}}
    executor._fitted_workflows = {}
    return executor


def test_wf_set_tune_random_result_is_workflowsetresults_not_collection():
    """The refactored branch assigns cv_results_data directly from
    wf_set.tune_random(...) -- confirms the type the finalize-gate isinstance
    check must accept."""
    model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [model])
    folds = vfold_cv(_regression_data(), v=3)

    results = wf_set.tune_random(
        resamples=folds,
        param_info={"tree_depth": {"range": (2, 10), "type": "int"}},
        size=3,
        n_jobs=1,
    )
    assert isinstance(results, WorkflowSetResults)
    assert not isinstance(results, _TuneResultsCollection)


def test_finalize_tuned_workflows_accepts_workflowsetresults():
    """End-to-end: the BE-1 finalization step (select_best -> finalize_workflow
    -> refit -> extract_outputs) must work when handed a genuine
    WorkflowSetResults, exactly as it already does for _TuneResultsCollection."""
    data = _regression_data()
    model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [model])
    wf_id = list(wf_set.workflows.keys())[0]

    folds = vfold_cv(data, v=3)
    results = wf_set.tune_random(
        resamples=folds,
        param_info={"tree_depth": {"range": (2, 10), "type": "int"}},
        size=3,
        n_jobs=1,
    )
    assert results.results  # sanity: tuning actually produced something

    executor = _executor_stub()
    train_data = data.iloc[:120]
    test_data = data.iloc[120:]

    outputs, coefficients, stats, model_stats = executor._finalize_tuned_workflows(
        cv_results_data=results,
        wf_set=wf_set,
        train_data=train_data,
        test_data=test_data,
        metric="rmse",
        outputs=[],
        coefficients=[],
        stats=[],
        model_stats=[],
        has_group=False,
        group_column=None,
        workflow_errors=[],
    )

    assert len(outputs) > 0
    assert len(stats) > 0
    assert wf_id in executor._fitted_workflows
    assert all(row.get("wflow_id") == wf_id for row in outputs)


def test_finalize_tuned_workflows_still_accepts_legacy_tuneresultscollection():
    """The old wrapper type (still used by the untouched tune_grid branch)
    must keep working after widening the isinstance check."""
    from py_tune import tune_grid

    data = _regression_data()
    model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [model])
    wf_id = list(wf_set.workflows.keys())[0]
    wf = wf_set.workflows[wf_id]

    folds = vfold_cv(data, v=3)
    grid = pd.DataFrame({"tree_depth": [2, 5, 8], ".config": ["c1", "c2", "c3"]})
    tune_result = tune_grid(wf, folds, grid=grid, n_jobs=1)
    tune_result._wflow_id = wf_id
    collection = _TuneResultsCollection([tune_result])

    executor = _executor_stub()
    train_data = data.iloc[:120]
    test_data = data.iloc[120:]

    outputs, coefficients, stats, model_stats = executor._finalize_tuned_workflows(
        cv_results_data=collection,
        wf_set=wf_set,
        train_data=train_data,
        test_data=test_data,
        metric="rmse",
        outputs=[],
        coefficients=[],
        stats=[],
        model_stats=[],
        has_group=False,
        group_column=None,
        workflow_errors=[],
    )

    assert len(outputs) > 0
    assert wf_id in executor._fitted_workflows


def test_per_workflow_param_info_with_empty_dict_entry_is_dropped_not_broadcast():
    """Regression for the concrete risk in the refactor: a per-workflow
    param_info dict built as {wf_id: (helper(...) or {})} must key every
    workflow explicitly. If a workflow were OMITTED instead of given `{}`,
    WorkflowSet._per_workflow_dict would fall back to broadcasting the whole
    dict (wrong shape) to that workflow instead of correctly failing it."""
    from py_parsnip import linear_reg

    tree_model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    linear_model = linear_reg().set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [tree_model, linear_model])
    wflow_ids = list(wf_set.workflows.keys())
    tree_id = next(w for w in wflow_ids if "decision_tree" in w)
    linear_id = next(w for w in wflow_ids if "linear_reg" in w)

    # Mirrors the executor's dict-comprehension exactly.
    per_workflow_param_info = {
        tree_id: {"tree_depth": {"range": (2, 10), "type": "int"}},
        linear_id: {},
    }

    folds = vfold_cv(_regression_data(), v=3)
    results = wf_set.tune_random(
        resamples=folds, param_info=per_workflow_param_info, size=3, n_jobs=1
    )
    result_ids = {r["wflow_id"] for r in results.results}
    assert result_ids == {tree_id}
