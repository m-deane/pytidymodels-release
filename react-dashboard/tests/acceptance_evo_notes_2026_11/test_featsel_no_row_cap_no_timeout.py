"""F3: the Feature Selection run has no row cap and no per-method timeout.

Before: ``RunRequest`` carried ``max_rows`` (default 2000) and
``timeout_seconds`` (default 120); the service kept the last 2000 dated rows
and killed any method that ran longer than the timeout.

After: every row with an outcome is used, and a slow method finishes with
status ``ok`` even when an old client still sends ``timeout_seconds``.

Real repo data: ``react-dashboard/backend/sample_data/jodi_crude_production.csv``
(13121 rows) and ``preem.csv``.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from services import feature_selection_service as service  # noqa: E402

SAMPLE_DIR = BACKEND / "sample_data"


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache.clear()
    app = FastAPI()
    app.include_router(data_routes.router, prefix="/api/data")
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.clear()


def test_run_contract_has_no_row_cap_or_timeout():
    request_fields = set(fs_route.RunRequest.model_fields)
    service_params = set(inspect.signature(service.run_feature_selection).parameters)
    assert {"max_rows", "timeout_seconds"} & request_fields == set()
    assert {"max_rows", "timeout_seconds"} & service_params == set()


def test_run_uses_every_row(client):
    loaded = client.post("/api/data/sample-datasets/jodi_crude_production/load")
    assert loaded.status_code == 200, loaded.text
    expected_rows = int(
        pd.read_csv(SAMPLE_DIR / "jodi_crude_production.csv")["value"].notna().sum()
    )
    assert expected_rows > 2000
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "value",
        "date_column": "date",
        "group_column": "country",
        "methods": [{"step": "step_select_variance_threshold", "params": {}}],
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["n_rows_used"] == expected_rows
    assert not [w for w in report["warnings"] if "max_rows" in w]
    assert report["results"][0]["status"] == "ok"


def test_slow_method_is_not_killed(client):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    # step_select_stability runs for several seconds on preem; an old client
    # field must not reintroduce a per-method deadline.
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "target",
        "date_column": "date",
        "timeout_seconds": 1,
        "methods": [{"step": "step_select_stability", "params": {}}],
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["status"] == "ok", (result["status"], result.get("error"))
    assert result["elapsed_seconds"] > 1
