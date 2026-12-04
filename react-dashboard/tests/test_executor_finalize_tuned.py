"""Regression test for BE-1: tuned workflows must be finalized before the
persisted model and its outputs are produced.

Fail-before: the dashboard fit each workflow with UNTUNED defaults; tuning ran
separately into cv_results_data but finalize_workflow was never called, so the
persisted model used default hyperparameters while the UI implied it was tuned.

Pass-after: _finalize_tuned_workflows applies select_best -> finalize_workflow ->
refit, replacing _fitted_workflows[wf_id] with the tuned model and rebuilding its
outputs/coefficients/stats rows.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_workflows import Workflow  # noqa: E402
from py_workflowsets import WorkflowSet  # noqa: E402
from py_parsnip.models.linear_reg import linear_reg  # noqa: E402
from py_tune import tune, tune_grid  # noqa: E402
from py_rsample import vfold_cv  # noqa: E402

from services.workflow_executor import WorkflowExecutor, _TuneResultsCollection  # noqa: E402


def _data(n=120):
    np.random.seed(0)
    return pd.DataFrame({
        "x1": np.random.randn(n),
        "x2": np.random.rand(n) * 5,
        "y": np.random.randn(n) + 3,
    })


def _make_executor(tmp_path, df):
    path = tmp_path / "d.csv"
    df.to_csv(path, index=False)
    config = {"column_roles": {"target": "y", "predictors": ["x1", "x2"]}}
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


@pytest.mark.slow
def test_finalize_applies_best_params_and_replaces_fit(tmp_path):
    df = _data()
    train = df.iloc[:90].copy()
    test = df.iloc[90:].copy()

    # Tunable workflow (penalty=tune()).
    spec = linear_reg(penalty=tune(), mixture=0.5).set_engine("sklearn")
    wf = Workflow().add_formula("y ~ x1 + x2").add_model(spec)
    wf_set = WorkflowSet.from_workflows([("wf1", wf)])

    # Run real tuning to get a TuneResults with a clearly-non-default best.
    cv = vfold_cv(train, v=3, seed=1)
    grid = pd.DataFrame({"penalty": [0.001, 0.01, 0.1, 1.0]})
    tr = tune_grid(workflow=wf, resamples=cv, grid=grid, metrics=None)
    tr._wflow_id = "wf1"
    cv_results = _TuneResultsCollection([tr])
    best = tr.select_best("rmse")

    ex = _make_executor(tmp_path, df)
    # Simulate the UNTUNED fit that ran first: persist a default-penalty fit and
    # a stale outputs/stats row tagged with the workflow id.
    untuned_fit = (
        Workflow().add_formula("y ~ x1 + x2")
        .add_model(linear_reg(penalty=0.0, mixture=0.5).set_engine("sklearn"))
        .fit(train)
    )
    ex._fitted_workflows = {"wf1": untuned_fit}
    outputs = [{"wflow_id": "wf1", "split": "train", "fitted": 1.0, "_stale": True}]
    coefficients = [{"wflow_id": "wf1", "term": "x1", "estimate": 99.0, "_stale": True}]
    stats = [{"wflow_id": "wf1", "metric": "rmse", "value": 99.0, "_stale": True}]
    model_stats = list(stats)

    outputs, coefficients, stats, model_stats = ex._finalize_tuned_workflows(
        cv_results_data=cv_results,
        wf_set=wf_set,
        train_data=train,
        test_data=test,
        metric="rmse",
        outputs=outputs,
        coefficients=coefficients,
        stats=stats,
        model_stats=model_stats,
        has_group=False,
        group_column=None,
        workflow_errors=[],
    )

    # 1. The persisted fit is now the TUNED model (best penalty != default 0.0).
    final_fit = ex._fitted_workflows["wf1"]
    final_penalty = final_fit.extract_spec_parsnip().args.get("penalty")
    assert final_penalty == pytest.approx(best["penalty"])
    assert final_penalty != 0.0

    # 2. The stale untuned rows were dropped and replaced with real rows.
    assert not any(r.get("_stale") for r in outputs)
    assert not any(r.get("_stale") for r in coefficients)
    assert not any(r.get("_stale") for r in stats)
    assert len(outputs) > 0
    assert len(coefficients) > 0
    # Fresh rows still carry the workflow id.
    assert all(r.get("wflow_id") == "wf1" for r in coefficients)
    # Real test metrics were recomputed for the tuned model.
    assert any(s.get("metric") == "test_rmse" or "test_rmse" in s for s in stats)
