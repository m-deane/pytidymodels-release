"""R15: dashboard routes call py_workflowsets.templates."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import templates as templates_route  # noqa: E402


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(templates_route.router, prefix="/api/templates")
    return TestClient(app)


def test_list_templates_matches_the_library():
    response = _client().get("/api/templates")
    assert response.status_code == 200
    ids = [item["id"] for item in response.json()]
    assert ids == ["core_tabular", "hybrid_ts"]


def test_materialize_core_tabular_includes_linear_regression():
    response = _client().post(
        "/api/templates/materialize",
        json={"template_id": "core_tabular", "formula": "y ~ ."},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    types = {model["model_type"] for model in body["models"]}
    assert "linear_reg" in types
    assert any("Normalize" in step or "normalize" in step for step in body["steps"])
    assert body["template_id"] == "core_tabular"


def test_hybrid_ts_requires_a_date_column():
    response = _client().post(
        "/api/templates/materialize",
        json={"template_id": "hybrid_ts", "formula": "y ~ ."},
    )
    assert response.status_code == 400
    assert "date_col" in response.json()["detail"]


def test_unknown_template_is_400():
    response = _client().post(
        "/api/templates/materialize",
        json={"template_id": "not_a_template", "formula": "y ~ ."},
    )
    assert response.status_code == 400
    assert "Unknown template_id" in response.json()["detail"]
