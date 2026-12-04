"""POST /api/automl/build models the dataset its ``file_id`` names.

Before the fix the route read whichever file in UPLOAD_DIR was written last,
so a later upload (another user's, or a session-only Feature Selection upload)
replaced the dataset being modelled. The real app, the real loader and the
real ``auto_ml`` run here; nothing is mocked.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(settings, name, folder)
    before = set(data_routes._data_cache)
    from main import app

    try:
        yield TestClient(app)
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _upload(client, frame: pd.DataFrame, name: str, query: str = "") -> str:
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    response = client.post(
        f"/api/data/upload{query}", files={"file": (name, buf.getvalue().encode(), "text/csv")}
    )
    assert response.status_code == 200, response.text
    return response.json()["file_id"]


def _signal(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {"x": x, "z": rng.normal(size=n), "sales": 2 * x + rng.normal(scale=0.1, size=n)}
    )


def _noise(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {"x": rng.normal(size=n), "z": rng.normal(size=n), "sales": rng.normal(size=n)}
    )


def test_build_uses_the_named_file_not_the_newest(client):
    first = _upload(client, _signal(120), "a.csv")
    # A later, session-only upload with the same outcome column: the newest file on disk.
    _upload(client, _noise(77), "b.csv", "?save=false")

    response = client.post(
        "/api/automl/build", json={"file_id": first, "preset": "quick", "outcome": "sales"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data_info"]["n_rows"] == 120
    assert body["leaderboard"]


def test_build_requires_a_file_id(client):
    _upload(client, _signal(120), "a.csv")
    response = client.post("/api/automl/build", json={"preset": "quick", "outcome": "sales"})
    assert response.status_code == 422


def test_unknown_file_id_is_404_and_names_no_other_file(client):
    _upload(client, _noise(77).rename(columns={"z": "secret_feature"}), "b.csv")
    response = client.post(
        "/api/automl/build",
        json={"file_id": "no-such-file", "preset": "quick", "outcome": "sales"},
    )
    assert response.status_code == 404
    assert "secret_feature" not in response.text
