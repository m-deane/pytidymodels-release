"""Regression tests: WorkflowSet.tune_bayes() / workflow_map("tune_bayes").

Prior to this fix, ``WorkflowSet.workflow_map`` only supported
``fn="fit_resamples"`` or ``fn="tune_grid"`` (raising ``ValueError`` for any
other function name), even though ``py_tune.tune_bayes`` has existed as a
standalone tuning method for some time. ``WorkflowSet`` had no ``tune_bayes``
method at all. This mirrors the existing ``tune_grid`` method/dispatch so
Bayesian optimization can drive a full workflow set, not just a single
workflow.
"""

import numpy as np
import pandas as pd
import pytest

from py_workflowsets import WorkflowSet
from py_parsnip import decision_tree
from py_rsample import vfold_cv
from py_tune import control_bayes


def _regression_data(n=150, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    return df


def _wf_set():
    model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    return WorkflowSet.from_cross(["y ~ x1 + x2", "y ~ x1"], [model])


def test_tune_bayes_method_exists_and_returns_results():
    df = _regression_data()
    wf_set = _wf_set()
    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=2)

    results = wf_set.tune_bayes(
        resamples=folds,
        param_info={"tree_depth": {"range": (2, 10), "type": "int"}},
        control=ctrl,
        n_jobs=1,
    )

    metrics = results.collect_metrics()
    assert not metrics.empty
    # Both preprocessors from the cross must be present.
    assert metrics["wflow_id"].nunique() == 2


def test_workflow_map_dispatches_tune_bayes():
    """workflow_map("tune_bayes", ...) must route to WorkflowSet.tune_bayes,
    not raise ValueError("Unknown function")."""
    df = _regression_data()
    wf_set = _wf_set()
    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=1)

    results = wf_set.workflow_map(
        "tune_bayes",
        resamples=folds,
        param_info={"tree_depth": {"range": (2, 10), "type": "int"}},
        control=ctrl,
        n_jobs=1,
    )

    assert not results.collect_metrics().empty


def test_tune_bayes_per_workflow_param_info():
    """A dict keyed by wflow_id gives each workflow its own search space,
    mirroring tune_grid's per-workflow grid dict support."""
    df = _regression_data()
    wf_set = _wf_set()
    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=1)

    wflow_ids = list(wf_set.workflows.keys())
    per_workflow = {
        wflow_ids[0]: {"tree_depth": {"range": (2, 5), "type": "int"}},
        wflow_ids[1]: {"tree_depth": {"range": (5, 10), "type": "int"}},
    }

    results = wf_set.tune_bayes(resamples=folds, param_info=per_workflow, control=ctrl, n_jobs=1)
    metrics = results.collect_metrics()
    assert set(metrics["wflow_id"].unique()) == set(wflow_ids)


def test_tune_bayes_one_bad_workflow_does_not_crash_the_set():
    """Mirrors W6 (tune_grid): a workflow that fails during tuning must not
    take down the whole WorkflowSet — it's dropped with a warning instead."""
    df = _regression_data()
    good_model = decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    wf_set = WorkflowSet.from_cross(["y ~ x1 + x2"], [good_model])

    # Inject a workflow whose formula references a column that doesn't exist,
    # so tune_bayes raises internally for that workflow only.
    from py_workflows import workflow

    bad_wf = workflow().add_formula("y ~ does_not_exist").add_model(good_model)
    wf_set.workflows["bad_wflow"] = bad_wf

    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=1)

    results = wf_set.tune_bayes(
        resamples=folds,
        param_info={"tree_depth": {"range": (2, 10), "type": "int"}},
        control=ctrl,
        n_jobs=1,
    )
    metrics = results.collect_metrics()
    assert "bad_wflow" not in set(metrics["wflow_id"].unique())
    assert not metrics.empty
