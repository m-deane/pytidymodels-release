"""POST /api/data/upload?save=false keeps an upload out of the saved datasets.

The Feature Selection page uploads with save=false unless the user ticks
"Also save to my datasets". Such a file is still usable by its file id (the
Feature Selection routes read it from disk), is not listed by GET /datasets,
and POST /datasets/save can save it later. Without the flag the upload saves
as before. Real files and real routes, no mocks.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    before = set(data_routes._data_cache)
    app = FastAPI()
    app.include_router(data_routes.router, prefix="/api/data")
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _csv() -> bytes:
    rng = np.random.default_rng(3)
    n = 40
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    frame["y"] = 2 * frame["x1"] + rng.normal(scale=0.1, size=n)
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    return buf.getvalue().encode()


def _upload(client, query: str = ""):
    return client.post(
        f"/api/data/upload{query}", files={"file": ("mine.csv", _csv(), "text/csv")}
    )


def _saved_ids(client):
    response = client.get("/api/data/datasets")
    assert response.status_code == 200
    return {d["file_id"] for d in response.json()}


def test_default_upload_is_saved(client):
    response = _upload(client)
    assert response.status_code == 200
    body = response.json()
    assert body["saved"] is True
    assert body["file_id"] in _saved_ids(client)
    assert (settings.UPLOAD_DIR / f"{body['file_id']}.meta.json").exists()


def test_save_false_upload_is_usable_but_not_listed(client):
    response = _upload(client, "?save=false")
    assert response.status_code == 200
    body = response.json()
    file_id = body["file_id"]
    assert body["saved"] is False
    assert body["rows"] == 40
    assert (settings.UPLOAD_DIR / f"{file_id}.csv").exists()
    assert not (settings.UPLOAD_DIR / f"{file_id}.meta.json").exists()
    assert file_id not in _saved_ids(client)

    # Still usable after the cache is dropped: read back from disk.
    data_routes._data_cache.pop(file_id, None)
    eda = client.get(f"/api/feature-selection/eda/{file_id}", params={"outcome": "y"})
    assert eda.status_code == 200
    assert {c["name"] for c in eda.json()["columns"]} >= {"x1", "x2", "y"}


def test_save_false_upload_can_be_saved_later_under_its_name(client):
    file_id = _upload(client, "?save=false").json()["file_id"]
    saved = client.post("/api/data/datasets/save", json={"file_id": file_id, "name": "mine.csv"})
    assert saved.status_code == 200
    assert saved.json()["name"] == "mine.csv"
    assert file_id in _saved_ids(client)
