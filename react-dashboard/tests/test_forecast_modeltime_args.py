"""R23: forecast route accepts modeltime horizon and interval aliases."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import forecast as forecast_route  # noqa: E402


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(forecast_route.settings, "RESULTS_DIR", tmp_path)
    app = FastAPI()
    app.include_router(forecast_route.router, prefix="/api/forecast")
    return TestClient(app)


def test_horizon_and_h_must_agree(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    response = client.post(
        "/api/forecast/generate",
        json={"workflow_id": "job1", "horizon": 4, "h": 6, "frequency": "D"},
    )
    assert response.status_code == 400
    assert "disagree" in response.json()["detail"]


def test_alpha_must_match_conf_interval(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    response = client.post(
        "/api/forecast/generate",
        json={
            "workflow_id": "job1",
            "h": 3,
            "frequency": "D",
            "conf_interval": 0.9,
            "alpha": 0.2,
        },
    )
    assert response.status_code == 400
    assert "coverage" in response.json()["detail"]


def test_interval_without_fitted_workflow_is_422(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    (tmp_path / "job1.json").write_text('{"outputs": []}', encoding="utf-8")
    response = client.post(
        "/api/forecast/generate",
        json={"workflow_id": "job1", "horizon": 2, "frequency": "D", "conf_interval": 0.8},
    )
    assert response.status_code == 422
    assert "fitted" in response.json()["detail"]


def test_fitted_forecast_honours_conf_interval_and_actual_data(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from py_parsnip.models.linear_reg import linear_reg
    from py_workflows import workflow

    dates = pd.date_range("2020-01-01", periods=24, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "x": [float(i) for i in range(24)],
            "y": [0.5 * i for i in range(24)],
        }
    )
    fitted = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    joblib.dump(fitted, tmp_path / "jobfit_fitted.pkl")
    (tmp_path / "jobfit.json").write_text('{"outputs": []}', encoding="utf-8")

    client = _client(tmp_path, monkeypatch)
    actual = frame.tail(2).copy()
    actual["date"] = actual["date"].dt.strftime("%Y-%m-%d")
    future = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-25", periods=3, freq="D").strftime("%Y-%m-%d"),
            "x": [24.0, 25.0, 26.0],
        }
    )
    response = client.post(
        "/api/forecast/generate",
        json={
            "workflow_id": "jobfit",
            "h": 3,
            "frequency": "D",
            "conf_interval": 0.9,
            "new_data": future.to_dict(orient="records"),
            "actual_data": actual.to_dict(orient="records"),
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["horizon"] == 3
    assert body["coverage"] == 0.9
    assert len(body["predictions"]) == 3
    assert body["lower"] is not None and len(body["lower"]) == 3
    assert body["upper"] is not None and len(body["upper"]) == 3
    assert body["reference_values"] is not None
    assert len(body["reference_values"]) == 2
    assert all(
        lower <= pred <= upper
        for lower, pred, upper in zip(body["lower"], body["predictions"], body["upper"])
    )


def test_integer_horizon_above_365_is_rejected(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    response = client.post(
        "/api/forecast/generate",
        json={"workflow_id": "job1", "horizon": 366, "frequency": "D"},
    )
    assert response.status_code == 400
    assert "365" in response.json()["detail"]


def test_phrase_across_leap_day_is_366(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    from py_parsnip.models.linear_reg import linear_reg
    from py_workflows import workflow

    dates = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "x": [float(i) for i in range(len(dates))],
            "y": [0.5 * i for i in range(len(dates))],
        }
    )
    fitted = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    joblib.dump(fitted, tmp_path / "leap_fitted.pkl")
    (tmp_path / "leap.json").write_text('{"outputs": []}', encoding="utf-8")
    client = _client(tmp_path, monkeypatch)

    rejected = client.post(
        "/api/forecast/preview",
        json={"workflow_id": "leap", "horizon": 366},
    )
    assert rejected.status_code == 400
    assert "365" in rejected.json()["detail"]

    preview = client.post(
        "/api/forecast/preview",
        json={"workflow_id": "leap", "h": "1 year"},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()["steps"] == 366

    invalid = client.post(
        "/api/forecast/generate",
        json={"workflow_id": "leap", "h": "next spring", "frequency": "D"},
    )
    assert invalid.status_code == 400
    assert "unsupported horizon" in invalid.json()["detail"]

    future = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=366, freq="D").strftime("%Y-%m-%d"),
            "x": [float(i) for i in range(365, 365 + 366)],
        }
    )
    response = client.post(
        "/api/forecast/generate",
        json={
            "workflow_id": "leap",
            "h": "1 year",
            "frequency": "D",
            "conf_interval": 0.95,
            "conf_method": "conformal_split",
            "new_data": future.to_dict(orient="records"),
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["horizon"] == 366
    assert body["coverage"] == 0.95
    assert len(body["predictions"]) == 366
    assert len(body["lower"]) == 366
    assert len(body["upper"]) == 366
    assert str(body["dates"][0]).startswith("2024-01-01")
    assert str(body["dates"][-1]).startswith("2024-12-31")
