"""Dataset sources of the Feature Selection picker.

The picker offers the Data tab's dataset and uploads, the bundled examples and
the saved datasets. Each of them must end in a file id that the Feature
Selection routes can profile. Real files and real routes, no mocks.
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


def _csv_bytes() -> bytes:
    rng = np.random.default_rng(20261115)
    n = 120
    x1 = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "x1": x1,
            "x2": rng.normal(size=n),
            "y": 2.0 * x1 + rng.normal(0.0, 0.3, size=n),
        }
    )
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue().encode()


def _eda(client, file_id):
    response = client.get("/api/feature-selection/eda/{0}".format(file_id))
    assert response.status_code == 200, response.text
    return response.json()


def _roles(eda):
    return {column["name"]: column["role"] for column in eda["columns"]}


def test_every_bundled_example_loads_and_its_declared_roles_fit_the_page(client):
    listing = client.get("/api/data/sample-datasets")
    assert listing.status_code == 200, listing.text
    examples = listing.json()
    assert examples, "the server lists no bundled example"
    for example in examples:
        # The same call the picker makes for an example entry.
        loaded = client.post("/api/data/samples/{0}/load".format(example["name"]))
        assert loaded.status_code == 200, loaded.text
        body = loaded.json()
        assert body["rows"] == example["rows"]
        eda = _eda(client, body["file_id"])
        assert eda["rows"] == example["rows"]
        roles = _roles(eda)
        # The roles the listing declares are the ones the page prefills, so
        # each must be a column the page accepts in that role.
        assert roles[example["default_outcome"]] == "numeric"
        if example["default_date"]:
            assert roles[example["default_date"]] == "datetime"
        if example["default_group"]:
            assert roles[example["default_group"]] == "categorical"


def test_an_uploaded_file_and_its_saved_copy_resolve(client):
    upload = client.post(
        "/api/data/upload", files={"file": ("picker_upload.csv", _csv_bytes(), "text/csv")}
    )
    assert upload.status_code == 200, upload.text
    file_id = upload.json()["file_id"]
    # An upload (the Data tab's or the page's own) is used by its file id.
    assert _eda(client, file_id)["rows"] == 120

    saved = client.post(
        "/api/data/datasets/save",
        json={
            "file_id": file_id,
            "name": "picker saved",
            "column_roles": [
                {"column": "y", "role": "outcome"},
                {"column": "date", "role": "date"},
            ],
        },
    )
    assert saved.status_code == 200, saved.text
    listed = client.get("/api/data/datasets").json()
    entry = next(d for d in listed if d["name"] == "picker saved")
    assert {r["role"]: r["column"] for r in entry["column_roles"]} == {
        "outcome": "y",
        "date": "date",
    }

    # A saved entry is loaded first; the id it answers with is the page's dataset.
    loaded = client.post("/api/data/datasets/{0}/load".format(entry["file_id"]))
    assert loaded.status_code == 200, loaded.text
    eda = _eda(client, loaded.json()["file_id"])
    assert eda["rows"] == 120
    assert _roles(eda)["y"] == "numeric"

    run = client.post(
        "/api/feature-selection/run",
        json={
            "file_id": loaded.json()["file_id"],
            "outcome": "y",
            "methods": [{"step": "step_select_variance_threshold", "params": {}}],
        },
    )
    assert run.status_code == 200, run.text
    assert run.json()["results"][0]["status"] == "ok"


def test_an_unknown_example_is_404(client):
    assert client.post("/api/data/samples/no_such_example/load").status_code == 404
