"""/api/signals: real uploads, real per-forecast-date refits, no stubs."""

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backend"))

from signals_fixture import DRIVERS, TARGET, build  # noqa: E402


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    cache = os.environ.get("SIGNALS_FIXTURE_DIR")
    return build(Path(cache) if cache else tmp_path_factory.mktemp("signals_fixture"))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("signals_backend")
    for name in ("UPLOAD_DIR", "RESULTS_DIR", "WORKFLOWS_DIR"):
        os.environ[name] = str(root / name.lower())
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as test_client:
        yield test_client


def _upload(client, path):
    with open(path, "rb") as handle:
        response = client.post("/api/data/upload", files={"file": (Path(path).name, handle, "text/csv")})
    assert response.status_code == 200, response.text
    return response.json()["file_id"]


def _poll(client, job_id, timeout=240):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/signals/status/{job_id}").json()
        if body["status"] != "running":
            return body
        time.sleep(0.5)
    raise AssertionError("job did not finish")


@pytest.fixture(scope="module")
def dataset(client, tables):
    ids = {k: _upload(client, v) for k, v in tables.items()}
    response = client.post("/api/signals/datasets", json={
        "fundamentals_file_id": ids["fundamentals"], "forwards_file_id": ids["forwards"],
        "settlements_file_id": ids["settlements"], "target": TARGET, "drivers": DRIVERS,
        "product_type": "spread"})
    assert response.status_code == 200, response.text
    return response.json()


def test_register_lists_forecast_dates_and_label(dataset):
    assert len(dataset["forecast_dates"]) >= 24
    assert dataset["label"] == "Research signal — not investment advice"
    assert "divergence_heatmap" in dataset["figure_kinds"]


def test_register_rejects_unknown_variable(client, tables):
    ids = {k: _upload(client, v) for k, v in tables.items()}
    response = client.post("/api/signals/datasets", json={
        "fundamentals_file_id": ids["fundamentals"], "forwards_file_id": ids["forwards"],
        "settlements_file_id": ids["settlements"], "target": "nope", "drivers": DRIVERS})
    assert response.status_code == 400
    assert "nope" in response.json()["detail"]


@pytest.fixture(scope="module")
def run_result(client, dataset):
    started = client.post("/api/signals/run", json={"dataset_id": dataset["dataset_id"],
                                                    "n_forecast_dates": 24})
    assert started.status_code == 200
    body = _poll(client, started.json()["job_id"])
    assert body["status"] == "completed", body
    return started.json()["job_id"], body["result"]


def test_run_returns_finite_point_in_time_signals(run_result):
    _, result = run_result
    assert result["n_forecast_dates"] == 24
    div = [r["divergence"] for r in result["panel"] if r["divergence"] is not None]
    assert len(div) > 100 and np.isfinite(div).all()
    assert result["n_complete_cohorts"] >= 10
    assert result["assessment"]["confidence"] != "insufficient_data"
    # each fair value was stamped with a vintage no later than its forecast date
    for row in result["panel"]:
        assert row["data_vintage"] <= row["observation_date"]
    assert result["label"].startswith("Research signal")


def test_run_matches_an_independent_refit(run_result, tables):
    """Recompute one forecast date's fair values outside the route."""
    from py_parsnip import linear_reg
    from py_workflows import workflow

    _, result = run_result
    df = pd.read_csv(tables["fundamentals"], parse_dates=["as_of_date", "date", "publication_date"])
    vintage = pd.Timestamp(result["panel"][-1]["observation_date"])
    vt = df[df.as_of_date == vintage]
    act = vt[vt.value_type == "vintage_actual"]
    wide = act.pivot_table(index="date", columns="variable", values="value", aggfunc="first")
    wide = wide[[TARGET] + DRIVERS].dropna().reset_index()
    fc = vt[vt.value_type == "fundamental_forecast"].pivot_table(
        index="date", columns="variable", values="value", aggfunc="first")[DRIVERS].dropna().reset_index()
    fit = workflow().add_formula(f"{TARGET} ~ {' + '.join(DRIVERS)}").add_model(linear_reg()).fit(
        wide[[TARGET] + DRIVERS])
    expected = dict(zip(fc.date.dt.strftime("%Y-%m"), fit.predict(fc[DRIVERS])[".pred"]))
    rows = [r for r in result["panel"] if r["observation_date"] == vintage.isoformat()]
    assert rows
    for row in rows:
        assert row["fundamental_value"] == pytest.approx(expected[row["target_period"]], rel=1e-9)


@pytest.mark.parametrize("kind", ["divergence_heatmap", "coverage_heatmap",
                                  "divergence_timeseries", "divergence_distribution"])
def test_figures_are_plotly_json(client, run_result, kind):
    job_id, _ = run_result
    response = client.get(f"/api/signals/figure/{job_id}/{kind}")
    assert response.status_code == 200, response.text
    assert response.json()["figure"]["data"]


def test_unknown_figure_kind_is_rejected(client, run_result):
    assert client.get(f"/api/signals/figure/{run_result[0]}/nope").status_code == 400


def test_backtest_has_one_result_per_fold_and_metric(client, dataset):
    started = client.post("/api/signals/backtest/run", json={
        "dataset_id": dataset["dataset_id"], "n_forecast_dates": 24, "n_folds": 3})
    body = _poll(client, started.json()["job_id"])
    assert body["status"] == "completed", body
    per_fold = body["result"]["per_fold"]
    assert {r["fold"] for r in per_fold} == {1, 2, 3}
    assert len(per_fold) == 6
    assert {r["metric"] for r in per_fold} == {"convergence_hit_rate", "signal_ic"}


def test_too_few_forecast_dates_is_rejected_up_front(client, dataset):
    dates = dataset["forecast_dates"][:3]
    response = client.post("/api/signals/run", json={
        "dataset_id": dataset["dataset_id"], "forecast_dates": dates})
    assert response.status_code == 400
    assert "at least" in response.json()["detail"]


def test_lookahead_input_is_a_422_naming_vintage_integrity_error(client, tables, tmp_path):
    """Rows published after their forecast date must not reach a job (or a 500)."""
    frame = pd.read_csv(tables["fundamentals"])
    latest = (frame.value_type == "vintage_actual") & (frame.as_of_date == frame.as_of_date.max())
    frame.loc[latest, "publication_date"] = "2099-01-01"
    tampered = tmp_path / "fundamentals_lookahead.csv"
    frame.to_csv(tampered, index=False)
    ids = {k: _upload(client, v) for k, v in tables.items()}
    ids["fundamentals"] = _upload(client, tampered)
    registered = client.post("/api/signals/datasets", json={
        "fundamentals_file_id": ids["fundamentals"], "forwards_file_id": ids["forwards"],
        "settlements_file_id": ids["settlements"], "target": TARGET, "drivers": DRIVERS,
        "product_type": "spread"})
    assert registered.status_code == 200, registered.text
    for path, extra in (("run", {}), ("backtest/run", {"n_folds": 3})):
        response = client.post(f"/api/signals/{path}", json={
            "dataset_id": registered.json()["dataset_id"], "n_forecast_dates": 12, **extra})
        assert response.status_code == 422, (path, response.text)
        detail = response.json()["detail"]
        assert detail["error_type"] == "VintageIntegrityError"
        assert "Look-ahead" in detail["message"]
        assert detail["violations"] and detail["violations"][0]["column"] == "publication_date"
        assert detail["violations"][0]["published"].startswith("2099-01-01")


def test_unknown_model_and_bad_dates_are_400_not_a_failed_job(client, dataset):
    base = {"dataset_id": dataset["dataset_id"]}
    bad_model = client.post("/api/signals/run", json={**base, "model": "bogus"})
    assert bad_model.status_code == 400 and "linear_reg" in bad_model.json()["detail"]
    bad_date = client.post("/api/signals/run", json={**base, "forecast_dates": ["notadate"] * 6})
    assert bad_date.status_code == 400
    unknown = client.post("/api/signals/run", json={**base, "forecast_dates": [
        f"1900-01-0{i}" for i in range(1, 8)]})
    assert unknown.status_code == 400 and "forecast dates" in unknown.json()["detail"]
    too_many_folds = client.post("/api/signals/backtest/run", json={
        **base, "n_forecast_dates": 6, "n_folds": 4})
    assert too_many_folds.status_code == 400


def test_empty_forward_curve_is_rejected_at_registration(client, tables, tmp_path):
    empty = tmp_path / "forwards_empty.csv"
    pd.read_csv(tables["forwards"]).iloc[:0].to_csv(empty, index=False)
    ids = {k: _upload(client, v) for k, v in tables.items()}
    ids["forwards"] = _upload(client, empty)
    response = client.post("/api/signals/datasets", json={
        "fundamentals_file_id": ids["fundamentals"], "forwards_file_id": ids["forwards"],
        "settlements_file_id": ids["settlements"], "target": TARGET, "drivers": DRIVERS})
    assert response.status_code == 400
    assert "forecast dates" in response.json()["detail"]


def test_job_and_panel_stores_are_bounded(client, dataset, monkeypatch):
    from api.routes import signals as routes

    monkeypatch.setattr(routes, "MAX_JOBS", 3)
    monkeypatch.setattr(routes, "MAX_DATASETS", 2)
    first = None
    for _ in range(5):
        started = client.post("/api/signals/run", json={
            "dataset_id": dataset["dataset_id"], "n_forecast_dates": 6})
        assert started.status_code == 200, started.text
        job_id = started.json()["job_id"]
        first = first or job_id
        assert _poll(client, job_id)["status"] == "completed"
    assert len(routes._jobs) <= 3 and len(routes._panels) <= 3
    assert client.get(f"/api/signals/status/{first}").status_code == 404
    assert client.get(f"/api/signals/status/{job_id}").status_code == 200
    assert len(routes._datasets) >= 1


def test_backtest_last_fold_absorbs_the_remainder():
    """25 dates / 3 folds: the latest forecast date must not be silently dropped."""
    from services import signals_service as svc

    dates = [pd.Timestamp("2024-01-01") + pd.DateOffset(months=i) for i in range(25)]
    folds = svc.split_folds(dates, 3)
    assert [len(f) for f in folds] == [8, 8, 9]
    assert folds[-1][-1] == dates[-1]
    assert sum(len(f) for f in folds) == 25


def test_backtest_with_remainder_dates_completes(client, dataset):
    started = client.post("/api/signals/backtest/run", json={
        "dataset_id": dataset["dataset_id"], "n_forecast_dates": 25, "n_folds": 3})
    body = _poll(client, started.json()["job_id"])
    assert body["status"] == "completed", body
    assert len(body["result"]["per_fold"]) == 6


def test_label_is_on_figures_and_on_running_status(client, dataset):
    label = "Research signal — not investment advice"
    started = client.post("/api/signals/run", json={
        "dataset_id": dataset["dataset_id"], "n_forecast_dates": 24})
    job_id = started.json()["job_id"]
    seen = []
    deadline = time.time() + 240
    while time.time() < deadline:
        body = client.get(f"/api/signals/status/{job_id}").json()
        seen.append(body)
        if body["status"] != "running":
            break
        time.sleep(0.2)
    assert seen[0]["status"] == "running"
    assert all(b["label"] == label for b in seen)
    assert seen[-1]["status"] == "completed"
    figure = client.get(f"/api/signals/figure/{job_id}/divergence_heatmap").json()
    assert figure["label"] == label


def _ts_interface_keys(name: str) -> set:
    import re

    source = (HERE.parent / "frontend" / "src" / "api" / "signals.ts").read_text(encoding="utf-8")
    body = re.search(rf"export interface {name}(?: extends \w+)? \{{(.*?)\n\}}", source, re.S).group(1)
    return set(re.findall(r"^\s{2}(\w+)\??:", body, re.M))


def test_run_result_keys_match_the_typescript_types(run_result):
    _, result = run_result
    ts_run = _ts_interface_keys("SignalsRunResult")
    assert set(result) == ts_run, set(result) ^ ts_run
    assert set(result["assessment"]) == _ts_interface_keys("SignalsAssessment")
    assert set(result["panel"][0]) == _ts_interface_keys("SignalsPanelRow")
    assert set(result["metrics"][0]) == _ts_interface_keys("SignalsMetricRow")


def test_register_and_backtest_keys_match_the_typescript_types(client, dataset):
    assert set(dataset) == _ts_interface_keys("SignalsDatasetResponse")
    started = client.post("/api/signals/backtest/run", json={
        "dataset_id": dataset["dataset_id"], "n_forecast_dates": 24, "n_folds": 3})
    body = _poll(client, started.json()["job_id"])["result"]
    assert set(body) == _ts_interface_keys("SignalsBacktestResult")
    assert set(body["per_fold"][0]) == _ts_interface_keys("SignalsFoldResult")
