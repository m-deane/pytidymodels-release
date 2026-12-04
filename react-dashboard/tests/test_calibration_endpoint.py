"""Acceptance tests for GET /api/results/{job_id}/calibration (R1).

The endpoint surfaces the REAL interval-calibration records the executor emits
(yardstick coverage / interval_width / winkler per model+alpha). It is GATED:
when a run did not compute prediction intervals, `available` is False and
`records` is empty, so the frontend never renders a fabricated reliability chart.
"""

import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()


def _write_result(results_dir: Path, job_id: str, payload: dict) -> None:
    with open(results_dir / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


def _calibrated_result() -> dict:
    return {
        "outputs": [],
        "coefficients": [],
        "stats": [],
        "calibration": [
            {
                "model_id": "lr | linear_reg",
                "wflow_id": "lr",
                "alpha": 0.1,
                "nominal_coverage": 0.9,
                "coverage": 0.88,
                "interval_width": 3.2,
                "winkler_score": 4.1,
                "n": 24,
            },
            {
                "model_id": "lr | linear_reg",
                "wflow_id": "lr",
                "alpha": 0.2,
                "nominal_coverage": 0.8,
                "coverage": 0.79,
                "interval_width": 2.4,
                "winkler_score": 3.0,
                "n": 24,
            },
        ],
    }


def test_calibration_available_with_records(client, tmp_path):
    _write_result(tmp_path / "results", "job_cal", _calibrated_result())
    r = client.get("/api/results/job_cal/calibration")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is True
    assert len(body["records"]) == 2
    rec = body["records"][0]
    assert rec["coverage"] == pytest.approx(0.88)
    assert rec["nominal_coverage"] == pytest.approx(0.9)
    assert rec["interval_width"] == pytest.approx(3.2)
    assert rec["winkler_score"] == pytest.approx(4.1)
    assert rec["n"] == 24


def test_calibration_unavailable_when_absent(client, tmp_path):
    """No calibration block → available False + empty records (gated, not 500)."""
    _write_result(tmp_path / "results", "job_nocal", {"outputs": [], "stats": []})
    r = client.get("/api/results/job_nocal/calibration")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is False
    assert body["records"] == []


def test_calibration_unavailable_when_null(client, tmp_path):
    """Explicit calibration: null (conformal disabled) → gated."""
    _write_result(tmp_path / "results", "job_nullcal", {"calibration": None})
    r = client.get("/api/results/job_nullcal/calibration")
    assert r.status_code == 200, r.text
    assert r.json()["available"] is False


def test_calibration_filtered_by_model(client, tmp_path):
    payload = _calibrated_result()
    payload["calibration"].append(
        {
            "model_id": "rf | rand_forest",
            "wflow_id": "rf",
            "alpha": 0.1,
            "nominal_coverage": 0.9,
            "coverage": 0.95,
            "interval_width": 5.0,
            "winkler_score": 5.5,
            "n": 24,
        }
    )
    _write_result(tmp_path / "results", "job_multi", payload)
    r = client.get("/api/results/job_multi/calibration", params={"model": "rf"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["available"] is True
    assert all(rec["wflow_id"] == "rf" for rec in body["records"])
    assert len(body["records"]) == 1
