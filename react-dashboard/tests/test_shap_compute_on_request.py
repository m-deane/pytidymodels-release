"""Compute SHAP for one model of a finished run, on request.

Before: a run made without SHAP (or on a server without the shap package) had
no way to get SHAP values short of running the whole workflow again, and the
SHAP view answered each of its plots with its own error. These tests cover
the two routes behind "Compute SHAP for this model": the status route, which
never computes, and the compute route, which explains the saved fit on the
run's own sample and writes the rows into the run's result file.

The fits, the test rows and the result file are real (a fitted linear_reg and
arima_reg workflow, a parquet file, a JSON file in a temporary results
directory). The shap package is not installed in every environment, so the
persistence tests replace ``ShapEngine.explain`` alone, as
test_shap_on_demand.py does; ``test_real_shap_values_are_saved`` runs the real
engine wherever shap is installed.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import interpret, results as results_routes  # noqa: E402
from api.routes.interpret import ShapModelRequest, compute_shap, get_shap_status  # noqa: E402
from config import settings  # noqa: E402
from py_interpret.shap_engine import ShapEngine  # noqa: E402
from py_parsnip import arima_reg, linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from services import shap_availability, shap_on_demand  # noqa: E402
from services.executor.result_serialize import shap_run_sample  # noqa: E402

JOB = "11111111-2222-3333-4444-555555555555"
LIN = "formula_1_linear_reg"
ARIMA = "formula_1_arima_reg"
OTHER = "formula_1_rand_forest"


def _data(n: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "country": np.where(np.arange(n) % 2 == 0, "Italy", "Norway"),
            "x1": x1,
            "x2": x2,
            "y": 2.0 * x1 - x2 + rng.normal(scale=0.1, size=n),
        }
    )


@pytest.fixture(scope="module")
def fits():
    data = _data()
    train, test = data.iloc[:140], data.iloc[140:].reset_index(drop=True)
    lin = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    arima = (
        workflow()
        .add_formula("y ~ date")
        .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
        .fit(train)
    )
    return {"lin": lin, "arima": arima, "test": test}


@pytest.fixture
def run(tmp_path, monkeypatch, fits):
    """A finished run on disk: result JSON, fitted pickle, test parquet. No SHAP rows."""
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    stored = {
        "outputs": [],
        "stats": [{"model_id": LIN, "metric": "rmse", "value": 0.1, "split": "test"}],
        # The executor writes an aliased model_stats as null.
        "model_stats": None,
        "shap_values": [
            {"wflow_id": OTHER, "model_id": OTHER, "observation_id": 0, "variable": "x1"}
        ],
        "metadata": {
            "group_column": "country",
            "date_column": "date",
            "shap_status": {
                "requested": False,
                "generated": False,
                "reason": None,
                "failures": {LIN: "an earlier failure", OTHER: "kept"},
            },
        },
    }
    (tmp_path / f"{JOB}.json").write_text(json.dumps(stored))
    joblib.dump({LIN: fits["lin"], ARIMA: fits["arima"]}, tmp_path / f"{JOB}_fitted.pkl")
    fits["test"].to_parquet(tmp_path / f"{JOB}_testdata.parquet")
    results_routes._forget_job_in_memory(JOB)
    yield tmp_path
    results_routes._forget_job_in_memory(JOB)


@pytest.fixture
def shap_missing(monkeypatch):
    monkeypatch.setattr(
        shap_availability,
        "shap_unavailable_reason",
        lambda: shap_availability.SHAP_NOT_INSTALLED_REASON,
    )


@pytest.fixture
def shap_present(monkeypatch):
    monkeypatch.setattr(shap_availability, "shap_unavailable_reason", lambda: None)


def _status(model_id: str, group=None):
    request = ShapModelRequest(workflow_id=JOB, model_id=model_id, group=group)
    return asyncio.run(get_shap_status(request))


def _compute(model_id: str, group=None):
    request = ShapModelRequest(workflow_id=JOB, model_id=model_id, group=group)
    return asyncio.run(compute_shap(request))


def _stored(run_dir: Path) -> dict:
    return json.loads((run_dir / f"{JOB}.json").read_text())


# --------------------------------------------------------------------- status


def test_status_without_shap_says_so_in_plain_words(run, shap_missing):
    status = _status(LIN)
    assert status.state == "unavailable"
    assert status.message == (
        "SHAP is not available on this server. Use Relationships or the Importance view instead."
    )
    # The install command is for the administrator, not the headline.
    assert "pip install shap==0.48.0" in status.admin_detail
    assert "pip" not in status.message


def test_status_refuses_a_model_type_shap_cannot_explain(run, shap_present):
    status = _status(ARIMA)
    assert status.state == "unsupported"
    assert "arima_reg" in status.message
    assert "Use Relationships or the Importance view instead." in status.message


def test_unsupported_is_reported_before_the_missing_package(run, shap_missing):
    assert _status(ARIMA).state == "unsupported"


def test_status_computable_then_ready_once_rows_exist(run, shap_present):
    assert _status(LIN).state == "computable"
    assert _status(OTHER).state == "ready"


def test_status_missing_when_the_run_kept_no_fit(run, shap_present):
    (run / f"{JOB}_fitted.pkl").unlink()
    status = _status(LIN)
    assert status.state == "missing"
    assert "did not keep the fitted model" in status.message


def test_status_missing_when_the_run_kept_no_test_rows(run, shap_present):
    (run / f"{JOB}_testdata.parquet").unlink()
    assert _status(LIN).state == "missing"


def test_status_does_not_compute(run, shap_present, monkeypatch):
    def _never(*_args, **_kwargs):
        raise AssertionError("the status route must not explain anything")

    monkeypatch.setattr(ShapEngine, "explain", _never)
    before = (run / f"{JOB}.json").read_bytes()
    assert _status(LIN).state == "computable"
    assert (run / f"{JOB}.json").read_bytes() == before


def test_unknown_or_unsafe_run_id_is_refused(run):
    with pytest.raises(HTTPException) as unknown:
        asyncio.run(get_shap_status(ShapModelRequest(workflow_id="no-such-run", model_id=LIN)))
    assert unknown.value.status_code == 404
    with pytest.raises(HTTPException) as unsafe:
        asyncio.run(compute_shap(ShapModelRequest(workflow_id="../../etc/passwd", model_id=LIN)))
    assert unsafe.value.status_code == 400


# -------------------------------------------------------------------- compute


def test_compute_without_shap_is_a_plain_503_and_changes_nothing(run, shap_missing):
    before = (run / f"{JOB}.json").read_bytes()
    with pytest.raises(HTTPException) as refused:
        _compute(LIN)
    assert refused.value.status_code == 503
    assert refused.value.detail == shap_on_demand.UNAVAILABLE_MESSAGE
    assert (run / f"{JOB}.json").read_bytes() == before


def test_compute_refuses_a_time_series_model(run, shap_present):
    with pytest.raises(HTTPException) as refused:
        _compute(ARIMA)
    assert refused.value.status_code == 422
    assert "arima_reg" in refused.value.detail
    assert "Traceback" not in refused.value.detail and "forge" not in refused.value.detail


def test_compute_of_an_unknown_model_is_a_404(run, shap_present):
    with pytest.raises(HTTPException) as refused:
        _compute("not_a_model_of_this_run")
    assert refused.value.status_code == 404


def _explain_recorder(calls: list):
    def fake_explain(fit, data, method="auto", background_size=50):
        calls.append(
            {"fit": fit, "index": list(data.index), "method": method, "bg": background_size}
        )
        rows = []
        for position in range(len(data)):
            rows.append(
                {
                    "observation_id": position,
                    "variable": "x1",
                    "shap_value": 0.5,
                    "feature_value": float("nan") if position == 0 else 1.0,
                    "base_value": 0.1,
                    "prediction": 0.6,
                }
            )
        return pd.DataFrame(rows)

    return fake_explain


def test_compute_uses_the_runs_own_step_and_saves_the_rows(run, shap_present, monkeypatch, fits):
    calls: list = []
    monkeypatch.setattr(ShapEngine, "explain", _explain_recorder(calls))
    results_routes._results_cache[JOB] = {"stale": True}

    saved = _compute(LIN)

    # The run's own sample (100 seed-42 test rows), method and background.
    expected = shap_run_sample(fits["test"])
    assert len(expected) == 100
    assert len(calls) == 1
    assert calls[0]["index"] == list(expected.index)
    assert calls[0]["method"] == "auto" and calls[0]["bg"] == 50
    assert type(calls[0]["fit"]).__name__ == "ModelFit"
    assert saved.model_id == LIN and saved.n_rows == 100 and saved.n_observations == 100

    stored = _stored(run)
    mine = [r for r in stored["shap_values"] if r["wflow_id"] == LIN]
    assert len(mine) == 100
    first = mine[0]
    assert first["model_id"] == LIN
    # Tagged like a run's rows: the panel group and the ISO date of the test row.
    assert first["row_group"] == expected["country"].iloc[0]
    assert first["date"] == expected["date"].iloc[0].isoformat()
    assert first["feature_value"] is None  # NaN is stored as null
    # Another model's rows and the aliased model_stats are untouched.
    assert [r for r in stored["shap_values"] if r["wflow_id"] == OTHER]
    assert stored["model_stats"] is None
    status = stored["metadata"]["shap_status"]
    assert status["generated"] is True
    assert status["failures"] == {OTHER: "kept"}
    assert status["computed_on_request"] == [LIN]
    # The cached copy of the run is dropped, so the views read the new rows.
    assert JOB not in results_routes._results_cache
    assert not list(run.glob("*.shap-tmp"))

    assert _status(LIN).state == "ready"
    reloaded = interpret._load_results(JOB)
    info = interpret._extract_shap_data(reloaded, model_id=LIN, job_id=JOB)
    assert info["features"] == ["x1"] and len(info["obs_shap"]) == 100


def test_computing_twice_replaces_the_rows(run, shap_present, monkeypatch):
    monkeypatch.setattr(ShapEngine, "explain", _explain_recorder([]))
    _compute(LIN)
    _compute(LIN)
    stored = _stored(run)
    assert len([r for r in stored["shap_values"] if r["wflow_id"] == LIN]) == 100


def test_a_failed_computation_keeps_its_cause_out_of_the_response(run, shap_present, monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("secret internal path /srv/app/model.pkl")

    monkeypatch.setattr(ShapEngine, "explain", _boom)
    before = (run / f"{JOB}.json").read_bytes()
    with pytest.raises(HTTPException) as refused:
        _compute(LIN)
    assert refused.value.status_code == 422
    assert refused.value.detail == shap_on_demand.FAILED_MESSAGE
    assert "secret" not in refused.value.detail
    assert (run / f"{JOB}.json").read_bytes() == before


def test_a_model_fitted_per_group_needs_a_group_and_gets_its_own_rows(
    run, shap_present, monkeypatch, fits
):
    joblib.dump(
        {f"{LIN}__Italy": fits["lin"], f"{LIN}__Norway": fits["lin"]},
        run / f"{JOB}_fitted.pkl",
    )
    status = _status(LIN)
    assert status.state == "unsupported"
    assert "Choose a group" in status.message

    calls: list = []
    monkeypatch.setattr(ShapEngine, "explain", _explain_recorder(calls))
    saved = _compute(LIN, group="Italy")
    sample = shap_run_sample(fits["test"])
    italy = sample[sample["country"] == "Italy"].head(50)
    assert calls[0]["index"] == list(italy.index)
    assert calls[0]["bg"] == min(30, len(italy))
    assert saved.group == "Italy"
    mine = [r for r in _stored(run)["shap_values"] if r["wflow_id"] == LIN]
    assert {r["group"] for r in mine} == {"Italy"}
    assert _stored(run)["metadata"]["shap_status"]["computed_on_request"] == [f"{LIN}/Italy"]


def test_a_second_computation_is_refused_while_one_runs(run, shap_present, monkeypatch):
    """A request that arrives during a computation is answered at once with a
    409 and holds no worker thread; nothing is computed or stored for it."""
    calls: list = []
    monkeypatch.setattr(ShapEngine, "explain", _explain_recorder(calls))
    before = _stored(run)
    assert shap_on_demand._compute_lock.acquire(blocking=False)
    try:
        with pytest.raises(HTTPException) as err:
            _compute(LIN)
    finally:
        shap_on_demand._compute_lock.release()
    assert err.value.status_code == 409
    assert err.value.detail == shap_on_demand.BUSY_MESSAGE
    assert calls == [] and _stored(run) == before

    # Once the first one is done the lock is free again, also after a refusal.
    _compute(LIN)
    assert len(calls) == 1
    assert shap_on_demand._compute_lock.acquire(blocking=False)
    shap_on_demand._compute_lock.release()


def test_real_shap_values_are_saved(run):
    pytest.importorskip("shap")
    saved = _compute(LIN)
    assert saved.n_observations == 100
    mine = [r for r in _stored(run)["shap_values"] if r["wflow_id"] == LIN]
    assert {r["variable"] for r in mine} >= {"x1", "x2"}
    by_row: dict = {}
    for r in mine:
        by_row.setdefault(r["observation_id"], []).append(r)
    rows = by_row[0]
    total = sum(r["shap_value"] for r in rows) + rows[0]["base_value"]
    assert total == pytest.approx(rows[0]["prediction"], abs=1e-6)
