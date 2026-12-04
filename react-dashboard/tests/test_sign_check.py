"""R11: sign-check route and JSON-safe coefficient sign columns."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import workflow as workflow_route  # noqa: E402
from services.workflow_executor import coefficient_records  # noqa: E402


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(workflow_route.router, prefix="/api/workflow")
    return TestClient(app)


def test_sign_check_flags_a_disagreement():
    response = _client().post(
        "/api/workflow/sign-check",
        json={
            "expected_signs": {"x": -1, "z": 1},
            "coefficients": [
                {"variable": "x", "coefficient": 2.0},
                {"variable": "z", "coefficient": 0.4},
            ],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_violations"] == 1
    by_name = {row["variable"]: row for row in body["rows"]}
    assert by_name["x"]["consistent"] is False
    assert by_name["z"]["consistent"] is True


def test_sign_check_rejects_a_sign_outside_the_set():
    response = _client().post(
        "/api/workflow/sign-check",
        json={"expected_signs": {"x": 2}, "coefficients": []},
    )
    assert response.status_code == 400
    assert "must be -1, 0, or 1" in response.json()["detail"]


def test_coefficient_records_turn_missing_signs_into_none():
    frame = pd.DataFrame(
        {
            "variable": ["x", "Intercept"],
            "coefficient": [1.5, 0.2],
            "expected_sign": [1, pd.NA],
            "sign_consistent": [True, pd.NA],
        }
    )
    records = coefficient_records(frame)
    assert records[0]["expected_sign"] == 1
    assert records[0]["sign_consistent"] is True
    assert records[1]["expected_sign"] is None
    assert records[1]["sign_consistent"] is None
    assert "<NA>" not in repr(records)
