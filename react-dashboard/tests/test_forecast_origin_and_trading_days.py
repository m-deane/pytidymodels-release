"""Forecast route: where a forecast starts, nested group ids and trading-day dates.

- A run fitted on the training split forecasts from the end of that split.
  ``POST /api/forecast/generate`` and ``/inputs`` now say so: ``fitted_end``
  / ``last_date`` is the end of the fitted data and ``observed_end`` the last
  observed date of the series, so the panel can say which forecast dates fall
  inside the observed data. ``/inputs`` also returns the predictor values the
  held-back test rows record on those dates (``recorded_values``).
- A nested run's results carry the model id ``"<wflow_id> | <model type>"``.
  ``/inputs`` resolved the per-group fit by suffix but left ``group_column``
  and ``group`` null for that id.
- Daily trading-day data (weekdays with exchange holidays) has no
  ``pd.infer_freq`` frequency, so ``/inputs`` listed no future dates and the
  library forecast fell back to an integer index.

Fits run through ``execute_workflow_sync`` on the bundled CSVs; nothing is
mocked.
"""

from __future__ import annotations

import json
import sys
import uuid
import warnings
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import forecast as forecast_route  # noqa: E402
from py_workflows import Workflow  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

SAMPLES = REPO / "react-dashboard" / "backend" / "sample_data"
REFINERY = SAMPLES / "refinery_margins.csv"
AIRPASSENGERS = SAMPLES / "airpassengers.csv"
FUTURES = SAMPLES / "commodity_futures.csv"
LINEAR = {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
ETS = {"name": "ets", "model_type": "exp_smoothing", "engine": "statsmodels", "params": {}}
LM = "formula_1_linear_reg"


def _run(results_dir, frame, roles, formula, fit_mode="standard", models=(LINEAR,)):
    job_id = str(uuid.uuid4())
    csv = results_dir / f"{job_id}_train.csv"
    frame.to_csv(csv, index=False)
    config = {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "formula", "formula": formula, "steps": []}],
        "models": list(models),
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode},
        "tuning": {"method": "none"},
        "cv": {"type": "time_series_cv", "enabled": False, "initial": 30, "assess": 6},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    execute_workflow_sync(str(csv), config, results_dir, job_id)
    assert (results_dir / f"{job_id}_fitted.pkl").exists()
    return job_id


def _gold() -> pd.DataFrame:
    frame = pd.read_csv(FUTURES, parse_dates=["date"])
    gold = frame[frame["commodity"] == "Gold"].sort_values("date").tail(400)
    return gold[["date", "close", "open", "volume"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("results")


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
    return _run(results_dir, frame, roles, "refinery_kbd ~ brent + dubai", "nested")


@pytest.fixture(scope="module")
def air_job(results_dir):
    frame = pd.read_csv(AIRPASSENGERS)
    outcome = [c for c in frame.columns if c != "date"][0]
    roles = {"target": outcome, "date": "date", "predictors": []}
    return _run(results_dir, frame, roles, f"{outcome} ~ 1", models=(ETS,)), frame


@pytest.fixture(scope="module")
def gold_job(results_dir):
    roles = {"target": "close", "date": "date", "predictors": ["open", "volume"]}
    return _run(results_dir, _gold(), roles, "close ~ open + volume")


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


def _nested_model_id(results_dir, job_id) -> str:
    stored = json.loads((results_dir / f"{job_id}.json").read_text())
    ids = {row.get("model_id") for row in stored["outputs"]}
    labelled = sorted(i for i in ids if isinstance(i, str) and " | " in i)
    assert labelled, ids
    return labelled[0]


def test_nested_inputs_keep_the_group_for_the_id_the_results_carry(client, results_dir, nested_job):
    model_id = _nested_model_id(results_dir, nested_job)
    inputs = _inputs(client, nested_job, model_id=model_id, group="Germany", horizon=3)

    assert inputs["group_column"] == "country"
    assert inputs["group"] == "Germany"


def test_nested_inputs_name_the_observed_end_and_the_recorded_values(
    client, results_dir, nested_job
):
    model_id = _nested_model_id(results_dir, nested_job)
    inputs = _inputs(client, nested_job, model_id=model_id, group="Germany", horizon=3)

    germany = pd.read_csv(REFINERY, parse_dates=["date"])
    germany = germany[germany["country"] == "Germany"].sort_values("date")
    assert inputs["observed_end"] == germany["date"].iloc[-1].date().isoformat()
    assert inputs["last_date"] < inputs["observed_end"]

    # The first forecast dates are rows the file has: their predictor values
    # are the file's own, not the last training values.
    assert sorted(inputs["recorded_values"]) == inputs["future_dates"]
    by_day = germany.set_index(germany["date"].dt.date.astype(str))
    for day, values in inputs["recorded_values"].items():
        assert values["brent"] == pytest.approx(float(by_day.loc[day, "brent"]))
        assert values["dubai"] == pytest.approx(float(by_day.loc[day, "dubai"]))


def test_forecast_reports_the_fitted_end_and_the_observed_end(client, air_job):
    job_id, frame = air_job
    response = client.post(
        "/api/forecast/generate", json={"workflow_id": job_id, "frequency": "auto", "horizon": 6}
    )
    assert response.status_code == 200, response.text
    body = response.json()

    dates = pd.to_datetime(frame["date"])
    fitted_end = dates.iloc[int(len(frame) * 0.8) - 1].date().isoformat()
    assert body["fitted_end"] == fitted_end
    assert body["observed_end"] == dates.iloc[-1].date().isoformat()
    # The forecast starts after the fitted data, inside the observed data.
    assert body["fitted_end"] < body["dates"][0][:10] <= body["observed_end"]


def test_trading_days_with_holidays_get_business_day_frequency():
    from py_workflows.forecast_args import infer_forecast_frequency

    dates = _gold()["date"]
    assert pd.infer_freq(dates) is None, "the sample must skip a holiday"
    assert infer_forecast_frequency(dates) == "B"
    # Weekly with one missing week keeps a 7-day step; monthly with a gap has none.
    weekly = pd.Series(pd.date_range("2024-01-07", periods=10, freq="W")).drop(index=4)
    assert pd.Timedelta(infer_forecast_frequency(weekly)) == pd.Timedelta(days=7)
    # A whole-day step reads as days on the panel, not hours.
    assert infer_forecast_frequency(weekly).freqstr == "7D"
    monthly = pd.Series(pd.date_range("2024-01-01", periods=10, freq="MS")).drop(index=4)
    assert infer_forecast_frequency(monthly) is None


def test_inputs_list_business_days_for_a_trading_day_series(client, gold_job):
    inputs = _inputs(client, gold_job, model_id=LM, horizon=5)

    assert len(inputs["future_dates"]) == 5
    expected = pd.bdate_range(pd.Timestamp(inputs["last_date"]), periods=6)[1:]
    assert inputs["future_dates"] == [stamp.date().isoformat() for stamp in expected]


def test_library_forecast_lays_out_business_days_for_trading_days():
    gold = _gold()
    fit = Workflow().add_formula("close ~ open").add_model(linear_reg()).fit(gold)
    future = pd.DataFrame({"open": [float(gold["open"].iloc[-1])] * 5})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        forecast = fit.forecast(horizon=5, new_data=future)
    expected = pd.bdate_range(gold["date"].iloc[-1], periods=6)[1:]
    assert list(pd.to_datetime(forecast["date"])) == list(expected)
