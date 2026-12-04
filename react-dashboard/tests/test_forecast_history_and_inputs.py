"""Forecast route: history for context, resolved frequency, and required inputs.

- ``POST /api/forecast/generate`` returns the observed outcome of the chosen
  model's series as history. Stored output rows keep it under ``actuals``;
  the route read ``actual`` and so returned no history at all.
- ``frequency`` answers 'auto' with the frequency found in the dates, and
  ``outcome`` names the forecast column.
- ``POST /api/forecast/inputs`` lists the model's own predictors (not every
  file column), the dates after the fitted data and each predictor's last
  value; rows built from that answer forecast.
- The refusal for a horizon-only forecast names every predictor and no
  endpoint or request field.

Fits run through ``execute_workflow_sync`` on ``_md/__data/preem.csv`` and
``_md/__data/refinery_margins.csv``; nothing is mocked.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import forecast as forecast_route  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

PREEM = REPO / "_md" / "__data" / "preem.csv"
REFINERY = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["mean_nwe_lsfo_crack_trade_month", "new_sweet_sr_margin"]
LINEAR = {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
TREE = {"name": "tree", "model_type": "decision_tree", "engine": "sklearn", "params": {}}
LM = "formula_1_linear_reg"


def _run(results_dir, frame, roles, formula, models, fit_mode="standard"):
    job_id = str(uuid.uuid4())
    csv = results_dir / f"{job_id}_train.csv"
    frame.to_csv(csv, index=False)
    config = {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "formula", "formula": formula, "steps": []}],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode},
        "tuning": {"method": "none"},
        "cv": {"type": "time_series_cv", "enabled": False, "initial": 30, "assess": 6},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    execute_workflow_sync(str(csv), config, results_dir, job_id)
    assert (results_dir / f"{job_id}_fitted.pkl").exists()
    return job_id


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("results")


@pytest.fixture(scope="module")
def preem_job(results_dir):
    """Two models on preem.csv; the file has more columns than the formula reads."""
    frame = pd.read_csv(PREEM, encoding="utf-8-sig")
    roles = {"target": "target", "date": "date", "predictors": PREDICTORS}
    return _run(results_dir, frame, roles, "target ~ " + " + ".join(PREDICTORS), [LINEAR, TREE])


@pytest.fixture(scope="module")
def nested_job(results_dir):
    frame = pd.read_csv(REFINERY)
    frame = frame[frame["country"].isin(["Germany", "Italy"])]
    roles = {
        "target": "refinery_kbd",
        "date": "date",
        "group": "country",
        "predictors": ["brent", "dubai"],
    }
    return _run(results_dir, frame, roles, "refinery_kbd ~ brent + dubai", [LINEAR], "nested")


@pytest.fixture
def client(results_dir, monkeypatch):
    monkeypatch.setattr(forecast_route.settings, "RESULTS_DIR", results_dir)
    app = FastAPI()
    app.include_router(forecast_route.router, prefix="/api/forecast")
    return TestClient(app)


def _inputs(client, job_id, **extra):
    response = client.post("/api/forecast/inputs", json={"workflow_id": job_id, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def _held_rows(inputs):
    """The rows the panel sends for 'hold each predictor at its last value'."""
    rows = []
    for date in inputs["future_dates"]:
        row = {inputs["date_column"]: date, **inputs["last_values"]}
        if inputs["group_column"]:
            row[inputs["group_column"]] = inputs["group"]
        rows.append(row)
    return rows


def _generate(client, job_id, rows=None, **extra):
    body = {"workflow_id": job_id, "frequency": "auto", **extra}
    if rows is not None:
        body["new_data"] = rows
    return client.post("/api/forecast/generate", json=body)


def test_stored_output_rows_keep_the_outcome_under_actuals(results_dir, preem_job):
    """The key the history is read from is the key a real run writes."""
    stored = json.loads((results_dir / f"{preem_job}.json").read_text())
    row = stored["outputs"][0]
    assert "actuals" in row and "actual" not in row


def test_forecast_returns_the_history_of_the_chosen_series(client, results_dir, preem_job):
    inputs = _inputs(client, preem_job, model_id=LM, horizon=6)
    response = _generate(client, preem_job, _held_rows(inputs), model_id=LM, horizon=6)
    assert response.status_code == 200, response.text
    body = response.json()

    stored = json.loads((results_dir / f"{preem_job}.json").read_text())
    observed = {}
    for row in stored["outputs"]:
        if row["wflow_id"] == LM and row["actuals"] is not None:
            observed.setdefault(row["date"], float(row["actuals"]))
    expected = sorted(observed.items())[-60:]

    assert body["historical_dates"] == [date for date, _ in expected]
    assert body["historical_values"] == pytest.approx([value for _, value in expected])
    # One point per date although the run stores the actuals once per model.
    assert len(set(body["historical_dates"])) == len(body["historical_dates"])
    assert len({row["wflow_id"] for row in stored["outputs"]}) == 2


def test_history_keeps_a_zero_and_takes_one_model(client):
    outputs = [
        {"date": "2024-02-01", "actuals": 0, "wflow_id": "a", "group": "global"},
        {"date": "2024-01-01", "actuals": 5.0, "wflow_id": "a", "group": "global"},
        {"date": "2024-01-01", "actuals": 5.0, "wflow_id": "b", "group": "global"},
        {"date": "2024-03-01", "actuals": None, "wflow_id": "a", "group": "global"},
    ]
    dates, values = forecast_route._history_from_outputs(outputs, "a", None)
    assert dates == ["2024-01-01", "2024-02-01"]
    assert values == [5.0, 0.0]
    assert forecast_route._history_from_outputs(outputs, None, None) == (dates, values)


def test_forecast_names_the_outcome_and_the_frequency_found(client, preem_job):
    inputs = _inputs(client, preem_job, model_id=LM, horizon=6)
    body = _generate(client, preem_job, _held_rows(inputs), model_id=LM, horizon=6).json()
    assert body["outcome"] == "target"
    assert body["frequency"] == "MS"
    explicit = _generate(
        client, preem_job, _held_rows(inputs), model_id=LM, horizon=6, frequency="D"
    )
    assert explicit.json()["frequency"] == "D"


def test_inputs_list_the_models_own_predictors_and_the_next_dates(client, preem_job):
    frame = pd.read_csv(PREEM, encoding="utf-8-sig")
    assert len(frame.columns) > len(PREDICTORS) + 2, "the file must hold unused columns"
    fitted_rows = frame.iloc[: int(len(frame) * 0.8)]

    inputs = _inputs(client, preem_job, model_id=LM, horizon=6)

    assert inputs["predictors"] == PREDICTORS
    assert inputs["date_column"] == "date"
    assert inputs["group_column"] is None
    assert inputs["steps"] == 6
    last = pd.Timestamp(fitted_rows["date"].iloc[-1])
    assert inputs["last_date"] == last.date().isoformat()
    expected_dates = pd.date_range(last, periods=7, freq="MS")[1:]
    assert inputs["future_dates"] == [stamp.date().isoformat() for stamp in expected_dates]
    for name in PREDICTORS:
        assert inputs["last_values"][name] == pytest.approx(float(fitted_rows[name].iloc[-1]))


def test_inputs_count_a_horizon_phrase(client, preem_job):
    inputs = _inputs(client, preem_job, model_id=LM, horizon="1 year")
    assert inputs["steps"] == 12
    assert len(inputs["future_dates"]) == 12


def test_rows_held_at_the_last_value_forecast(client, preem_job):
    inputs = _inputs(client, preem_job, model_id=LM, horizon=6)
    refused = _generate(client, preem_job, model_id=LM, horizon=6)
    assert refused.status_code == 422

    response = _generate(client, preem_job, _held_rows(inputs), model_id=LM, horizon=6)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["is_real"] is True
    assert [date[:10] for date in body["dates"]] == inputs["future_dates"]
    # A linear model on constant inputs predicts one value.
    assert body["predictions"] == pytest.approx([body["predictions"][0]] * 6)


def test_refusal_names_every_predictor_and_no_endpoint(client, preem_job):
    response = _generate(client, preem_job, model_id=LM, horizon=6)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    for name in PREDICTORS:
        assert name in detail
    for wording in ("/api/", "POST", "ForecastRequest", "new_data"):
        assert wording not in detail, detail


def test_nested_inputs_carry_the_group_column(client, nested_job):
    inputs = _inputs(client, nested_job, model_id=LM, group="Italy", horizon=4)

    assert inputs["predictors"] == ["brent", "dubai"]
    assert inputs["group_column"] == "country"
    assert inputs["group"] == "Italy"
    assert len(inputs["future_dates"]) == 4

    rows = _held_rows(inputs)
    assert all(row["country"] == "Italy" for row in rows)
    response = _generate(client, nested_job, rows, model_id=LM, group="Italy", horizon=4)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["predictions"]) == 4
    # History is Italy's own series, not Germany's.
    frame = pd.read_csv(REFINERY)
    italy = frame[frame["country"] == "Italy"].sort_values("date")
    assert body["historical_values"] == pytest.approx(
        [float(v) for v in italy["refinery_kbd"].tail(60)]
    )


def test_inputs_for_an_unknown_run_is_a_404(client):
    response = client.post("/api/forecast/inputs", json={"workflow_id": str(uuid.uuid4())})
    assert response.status_code == 404
    assert "/api/" not in response.json()["detail"]


def test_inputs_refuse_a_horizon_too_long_to_list(client, preem_job):
    response = client.post(
        "/api/forecast/inputs",
        json={"workflow_id": preem_job, "model_id": LM, "horizon": "600 years"},
    )
    assert response.status_code == 422, response.text
    assert "choose a shorter horizon" in response.json()["detail"]
