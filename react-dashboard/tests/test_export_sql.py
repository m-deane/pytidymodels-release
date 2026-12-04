"""POST /api/export/sql returns the fitted workflow's scoring query."""

import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_recipes import recipe  # noqa: E402
from py_workflows import workflow  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x1": rng.normal(size=30), "y": rng.normal(size=30)})
    train["y"] = train["y"] + train["x1"]
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_center(["x1"]))
        .add_model(linear_reg())
        .fit(train)
    )
    joblib.dump({"wf": fit}, tmp_path / "jobsql_fitted.pkl")
    return TestClient(app)


def test_export_sql_returns_select(client):
    response = client.post(
        "/api/export/sql",
        json={"job_id": "jobsql", "table": "scoring", "dialect": "sqlite"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["sql"].startswith("SELECT")
    assert 'FROM "scoring"' in body["sql"]


def test_export_sql_missing_job(client):
    response = client.post("/api/export/sql", json={"job_id": "missing"})
    assert response.status_code == 404
