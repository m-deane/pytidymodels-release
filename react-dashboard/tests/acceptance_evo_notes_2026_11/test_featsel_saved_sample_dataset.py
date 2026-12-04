"""F1: a dataset loaded in the Data tab and saved there must be selectable on the
Feature Selection page.

The Data tab's "Save current dataset" button calls ``POST /api/data/datasets/save``
with the loaded file id. For a bundled sample dataset the frame only lives in the
in-memory cache, so the save returned 404 ("Data file not found") and the dataset
never reached ``GET /api/data/datasets``, which is the list the Feature Selection
dataset picker reads.

Real repo data: ``react-dashboard/backend/sample_data/preem.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402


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


def test_sample_dataset_saved_in_data_tab_is_listed_and_profiled(client):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    file_id = loaded.json()["file_id"]

    saved = client.post("/api/data/datasets/save", json={"file_id": file_id, "name": "preem"})
    assert saved.status_code == 200, saved.text

    listed = client.get("/api/data/datasets")
    assert listed.status_code == 200
    assert file_id in [row["file_id"] for row in listed.json()]

    # The Feature Selection picker loads the saved id, then profiles it. Both
    # must work after the in-memory cache is gone (a backend restart).
    data_routes._data_cache.clear()
    reloaded = client.post("/api/data/datasets/{0}/load".format(file_id))
    assert reloaded.status_code == 200, reloaded.text
    eda = client.get("/api/feature-selection/eda/{0}".format(file_id))
    assert eda.status_code == 200, eda.text
    assert "target" in [c["name"] for c in eda.json()["columns"]]
