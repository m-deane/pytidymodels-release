"""Regression: dashboard tune_bayes (and sibling tune_* methods) must scope
each workflow's param_info/grid to that workflow's own model type.

``WorkflowExecutor._extract_param_info(models_config)`` merges every
configured model's tunable params into one flat dict keyed by param name.
Before this fix, the tune_bayes/tune_random/tune_race_anova/
tune_race_win_loss/tune_sim_anneal/tune_genetic branches all passed that
combined multi-model dict unfiltered to *every* workflow in the set. In a
WorkflowSet with more than one tuned model TYPE (e.g. linear_reg +
decision_tree, both with tunable params configured), a workflow received
params that don't belong to its own model (e.g. a decision_tree workflow
being handed `penalty`), which fails at fit time for every CV fold and
silently drops that workflow out of `cv_results_data` (only a backend
`logger.warning`, invisible in the UI). ``tune_grid`` already avoided this
by filtering ``models_config`` to the workflow's own ``model_type`` first;
``_per_workflow_param_info``/``_per_workflow_models`` extend that same
filtering to every other tune_* method.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _executor_stub() -> WorkflowExecutor:
    """A WorkflowExecutor with __init__ skipped -- _extract_param_info,
    _per_workflow_param_info, and _per_workflow_models are pure functions of
    their arguments and touch no instance state, so this avoids needing a
    real data file / full dashboard config just to unit-test them."""
    return WorkflowExecutor.__new__(WorkflowExecutor)


def _multi_model_config():
    return [
        {
            "model_type": "linear_reg",
            "params": {"penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}},
        },
        {
            "model_type": "decision_tree",
            "params": {"tree_depth": {"type": "tune", "range": [2, 10]}},
        },
    ]


class _FakeSpec:
    def __init__(self, model_type):
        self.model_type = model_type


class _FakeWorkflow:
    def __init__(self, model_type):
        self.spec = _FakeSpec(model_type)


def test_extract_param_info_merges_across_model_types():
    """Baseline: confirms the merge that makes unfiltered use unsafe."""
    executor = _executor_stub()
    merged = executor._extract_param_info(_multi_model_config())
    assert set(merged.keys()) == {"penalty", "tree_depth"}


def test_per_workflow_param_info_scopes_to_own_model_type():
    executor = _executor_stub()
    models_config = _multi_model_config()

    linear_wf = _FakeWorkflow("linear_reg")
    tree_wf = _FakeWorkflow("decision_tree")

    linear_info = executor._per_workflow_param_info(linear_wf, models_config)
    tree_info = executor._per_workflow_param_info(tree_wf, models_config)

    assert set(linear_info.keys()) == {"penalty"}
    assert set(tree_info.keys()) == {"tree_depth"}


def test_per_workflow_models_falls_back_to_full_list_when_no_match():
    """Mirrors tune_grid's existing `wf_models or models_config` fallback:
    an unrecognized model_type (e.g. no spec attached) must not silently
    resolve to an empty param space -- it falls back to the full config."""
    executor = _executor_stub()
    models_config = _multi_model_config()
    unknown_wf = _FakeWorkflow("some_unregistered_type")

    resolved = executor._per_workflow_models(unknown_wf, models_config)
    assert resolved == models_config


def test_tune_bayes_end_to_end_with_two_model_types_both_succeed():
    """The actual bug repro: a merged param_info handed unfiltered to
    tune_bayes crashes every fold for the non-matching model type. With
    per-workflow filtering, both model types succeed independently."""
    from py_workflows import workflow
    from py_parsnip import linear_reg, decision_tree
    from py_rsample import vfold_cv
    from py_tune import tune_bayes, control_bayes

    rng = np.random.default_rng(0)
    n = 150
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=1)

    executor = _executor_stub()
    models_config = _multi_model_config()

    linear_wf_obj = workflow().add_formula("y ~ x1 + x2").add_model(
        linear_reg(penalty=0.1).set_engine("sklearn").set_mode("regression")
    )
    tree_wf_obj = workflow().add_formula("y ~ x1 + x2").add_model(
        decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    )

    for wf_obj, model_type in [(linear_wf_obj, "linear_reg"), (tree_wf_obj, "decision_tree")]:
        fake_wf = _FakeWorkflow(model_type)
        wf_param_info = executor._per_workflow_param_info(fake_wf, models_config)
        assert wf_param_info  # each model type must resolve to its OWN non-empty spec

        result = tune_bayes(
            wf_obj, folds, param_info=wf_param_info, control=ctrl, n_jobs=1
        )
        metrics = result.collect_metrics()
        assert not metrics.empty


def test_tune_bayes_unfiltered_merge_fails_for_mismatched_model_type():
    """Demonstrates the pre-fix failure mode directly: handing the full
    cross-model merge to a decision_tree workflow (which has no `penalty`
    param) breaks every fold."""
    from py_workflows import workflow
    from py_parsnip import decision_tree
    from py_rsample import vfold_cv
    from py_tune import tune_bayes, control_bayes

    rng = np.random.default_rng(0)
    n = 150
    df = pd.DataFrame({"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.standard_normal(n) * 0.5
    folds = vfold_cv(df, v=3)
    ctrl = control_bayes(n_initial=2, n_iter=1)

    tree_wf_obj = workflow().add_formula("y ~ x1 + x2").add_model(
        decision_tree(tree_depth=5).set_engine("sklearn").set_mode("regression")
    )

    executor = _executor_stub()
    merged_param_info = executor._extract_param_info(_multi_model_config())

    with pytest.raises(Exception):
        tune_bayes(tree_wf_obj, folds, param_info=merged_param_info, control=ctrl, n_jobs=1)
