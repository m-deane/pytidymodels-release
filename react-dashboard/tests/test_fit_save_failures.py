"""A run keeps every fit it can save and says which fits it could not.

Before:
- a run with ``dynamic_reg`` (PyMC) kept no fitted model for any model: the
  executor wrote every fit to one joblib file, the PyMC model inside the
  dynamic_reg fit could not be pickled, and the whole file was deleted with a
  log line only. SHAP then told the user to "run the workflow again with SHAP
  turned on" and Forecast to "re-run with forecasting enabled", neither of which
  was off;
- conformal intervals of a raw-path model were skipped with a log line only;
- ``linear_reg`` with the pymc engine and ``draws``/``tune``/``chains`` failed
  with a bare "No valid models could be created" (the knobs reached the
  ``linear_reg()`` factory), and PyMC models ignored the run's random seed.

Every fit and run here is real: real workflows fitted on real data, the real
``execute_workflow_sync`` the ``/api/workflow/run`` route calls.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import results as results_routes  # noqa: E402
from api.routes.forecast import _build_forecast_from_results  # noqa: E402
from api.routes.interpret import ShapModelRequest, get_shap_status  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_recipes import recipe  # noqa: E402
from py_workflows import workflow  # noqa: E402
from services import shap_availability  # noqa: E402
from services.fit_store import SAVE_FAILURES_KEY  # noqa: E402
from services.workflow_executor import (  # noqa: E402
    WorkflowExecutor,
    _persist_fitted_object,
    _record_fit_save_failures,
    execute_workflow_sync,
)

PREEM = BACKEND / "sample_data" / "preem.csv"
JOB = "5a5a5a5a-0000-4000-8000-00000000f006"
OK = "formula_ok"
BAD = "formula_bad"


def _data(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": 3.0 * x + rng.normal(scale=0.2, size=n)})


@pytest.fixture(scope="module")
def two_fits():
    """A fit that pickles and a real fit that cannot (a recipe holding a lambda)."""
    data = _data()
    ok = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(data)
    rec = recipe(data, "y ~ x").step_mutate({"x2": lambda d: d["x"] * 2})
    bad = workflow().add_recipe(rec).add_model(linear_reg()).fit(data)
    with pytest.raises(Exception):
        joblib.dump(bad, Path("/dev/null"))
    return {OK: ok, BAD: bad}, data


def _stored_run(tmp_path: Path, fits: dict) -> dict:
    executor = SimpleNamespace(_fitted_workflows=fits, _nested_fits={})
    results = {"status": "completed", "workflow_errors": [], "metadata": {}, "outputs": []}
    failures = _persist_fitted_object(executor, results, tmp_path, JOB)
    _record_fit_save_failures(results, failures)
    return results


def test_one_unsaveable_fit_does_not_lose_the_others(tmp_path, two_fits):
    fits, data = two_fits
    results = _stored_run(tmp_path, fits)

    saved = joblib.load(tmp_path / f"{JOB}_fitted.pkl")
    assert list(saved) == [OK]
    pd.testing.assert_frame_equal(saved[OK].predict(data), fits[OK].predict(data))

    failures = results["metadata"][SAVE_FAILURES_KEY]
    assert [f["key"] for f in failures] == [BAD]
    assert failures[0]["model_type"] == "linear_reg"
    warnings = [e for e in results["workflow_errors"] if e.get("kind") == "warning"]
    assert [w["wflow_id"] for w in warnings] == [BAD]
    assert "could not be saved" in warnings[0]["error"]
    assert results["status"] == "completed_with_errors"


def test_every_fit_saved_records_nothing(tmp_path, two_fits):
    fits, _ = two_fits
    results = _stored_run(tmp_path, {OK: fits[OK]})
    assert SAVE_FAILURES_KEY not in results["metadata"]
    assert results["workflow_errors"] == []
    assert results["status"] == "completed"


def test_shap_and_forecast_name_the_save_failure(tmp_path, monkeypatch, two_fits):
    fits, _ = two_fits
    results = _stored_run(tmp_path, fits)
    (tmp_path / f"{JOB}.json").write_text(json.dumps(results))
    _data().to_parquet(tmp_path / f"{JOB}_testdata.parquet")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(shap_availability, "shap_unavailable_reason", lambda: None)
    results_routes._forget_job_in_memory(JOB)
    try:
        status = asyncio.run(
            get_shap_status(ShapModelRequest(workflow_id=JOB, model_id=f"{BAD} | linear_reg"))
        )
    finally:
        results_routes._forget_job_in_memory(JOB)
    assert status.state == "missing"
    assert "could not be saved" in status.message
    assert "SHAP turned on" not in status.message

    # The stored rows hold the model's fitted values, but no forecast rows.
    results["outputs"] = [
        {"model_id": BAD, "date": "2020-01-01", "actual": 1.0, "fitted": 1.1, "split": "train"},
        {"model_id": BAD, "date": "2020-01-02", "actual": 2.0, "fitted": 1.9, "split": "test"},
    ]
    with pytest.raises(HTTPException) as exc:
        _build_forecast_from_results(results, horizon=3, frequency="D", model_id=BAD)
    assert exc.value.status_code == 404
    assert "could not be saved" in exc.value.detail
    assert "forecasting enabled" not in exc.value.detail


# ------------------------------------------------------------- real run


def _preem_config(models: list) -> dict:
    return {
        "data_file_id": "preem",
        "column_roles": {
            "target": "target",
            "date": "date",
            "predictors": ["new_sweet_sr_margin", "totaltar"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "target ~ new_sweet_sr_margin + totaltar", "steps": []}
        ],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {
            "n_jobs": 1,
            "generate_shap": False,
            "random_seed": 7,
            "conformal_intervals": True,
        },
    }


LINEAR = {"name": "Linear", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
MCMC = {"draws": 60, "tune": 60, "chains": 1}


def test_dynamic_reg_run_keeps_every_fit_and_warns_about_conformal(tmp_path):
    pytest.importorskip("pymc")
    dyn = {"name": "Dynamic", "model_type": "dynamic_reg", "engine": "pymc", "params": MCMC}
    results = execute_workflow_sync(str(PREEM), _preem_config([LINEAR, dyn]), tmp_path, JOB)

    saved = joblib.load(tmp_path / f"{JOB}_fitted.pkl")
    assert len(saved) == 2
    model_types = {wf.fit.spec.model_type for wf in saved.values()}
    assert model_types == {"linear_reg", "dynamic_reg"}
    dyn_fit = next(wf for wf in saved.values() if wf.fit.spec.model_type == "dynamic_reg")
    # The run's seed reached the MCMC sampler.
    assert dyn_fit.fit.spec.args["random_seed"] == 7
    assert SAVE_FAILURES_KEY not in results["metadata"]

    conformal = [
        e
        for e in results["workflow_errors"]
        if e.get("kind") == "warning" and "Conformal" in e["error"]
    ]
    assert len(conformal) == 1
    assert "dynamic_reg" in conformal[0]["wflow_id"] or "dynamic_reg" in conformal[0]["error"]
    stored = json.loads((tmp_path / f"{JOB}.json").read_text())
    assert stored["workflow_errors"] == results["workflow_errors"]


def test_linear_reg_pymc_takes_the_sampler_knobs_and_the_run_seed(tmp_path):
    executor = WorkflowExecutor(
        data_path=str(PREEM), config=_preem_config([LINEAR]), results_dir=tmp_path
    )
    spec = executor._create_model(
        {"name": "Bayes", "model_type": "linear_reg", "engine": "pymc", "params": MCMC}
    )
    assert spec.engine == "pymc"
    assert {k: spec.args[k] for k in MCMC} == MCMC
    assert spec.args["random_seed"] == 7

    # A non-MCMC engine is not given a seed it has no use for.
    plain = executor._create_model(LINEAR)
    assert "random_seed" not in plain.args


def test_a_model_that_cannot_be_created_is_reported_with_its_cause(tmp_path):
    broken = {
        "name": "Broken",
        "model_type": "linear_reg",
        "engine": "sklearn",
        "params": {"no_such_knob": 3},
    }
    with pytest.raises(ValueError) as exc:
        execute_workflow_sync(str(PREEM), _preem_config([broken]), tmp_path, JOB)
    assert "Broken" in str(exc.value)
    assert "no_such_knob" in str(exc.value)

    # With another model that works, the run goes on and names the failure.
    results = execute_workflow_sync(str(PREEM), _preem_config([broken, LINEAR]), tmp_path, JOB)
    errors = [e for e in results["workflow_errors"] if e["wflow_id"] == "Broken"]
    assert len(errors) == 1
    assert "Model creation failed" in errors[0]["error"]
    assert "no_such_knob" in errors[0]["error"]
