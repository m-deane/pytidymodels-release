"""A data file that was never saved to the datasets list can still be deleted.

``POST /api/data/upload?save=false`` (the Feature Selection page's default) and
``POST /api/data/datasets/derive`` write a data file with no ``.meta.json``
sidecar. ``DELETE /api/data/datasets/{file_id}?delete_data=true`` used to
answer 404 for them because it looked only for the sidecar, so nothing could
remove the file. The real app and the real upload route run here.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    before = set(data_routes._data_cache)
    from main import app

    try:
        yield TestClient(app)
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-08", "2024-01-08"],
            "region": ["North", "South", "North", "South"],
            "sales": [10, 12, 11, 13],
            "price": [1.2, 1.3, 1.2, 1.4],
        }
    )


def _upload(client, query: str = "") -> str:
    buf = io.StringIO()
    _frame().to_csv(buf, index=False)
    response = client.post(
        f"/api/data/upload{query}",
        files={"file": ("sales.csv", buf.getvalue().encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return response.json()["file_id"]


def _files() -> set:
    return {path.name for path in settings.UPLOAD_DIR.iterdir()}


def _listed(client) -> set:
    response = client.get("/api/data/datasets")
    assert response.status_code == 200, response.text
    body = response.json()
    rows = body["datasets"] if isinstance(body, dict) else body
    return {row["file_id"] for row in rows}


def test_a_session_only_upload_is_deleted_by_its_id(client):
    file_id = _upload(client, "?save=false")
    assert _files() == {f"{file_id}.csv"}
    assert file_id not in _listed(client)

    response = client.delete(f"/api/data/datasets/{file_id}", params={"delete_data": "true"})
    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ok", "file_id": file_id, "data_deleted": True}
    assert _files() == set()
    assert file_id not in data_routes._data_cache
    # The id no longer loads anything.
    assert client.get(f"/api/data/preview/{file_id}").status_code == 404

    again = client.delete(f"/api/data/datasets/{file_id}", params={"delete_data": "true"})
    assert again.status_code == 404


def test_a_derived_copy_is_deleted_by_its_id_and_its_parent_is_untouched(client):
    parent = _upload(client)
    derived = client.post(
        "/api/data/datasets/derive",
        json={"file_id": parent, "group_column": "region", "drop_groups": ["South"]},
    )
    assert derived.status_code == 200, derived.text
    copy_id = derived.json()["file_id"]
    assert not (settings.UPLOAD_DIR / f"{copy_id}.meta.json").exists()
    copy_files = {name for name in _files() if name.startswith(copy_id)}
    assert len(copy_files) == 1

    response = client.delete(f"/api/data/datasets/{copy_id}", params={"delete_data": "true"})
    assert response.status_code == 200, response.text
    assert _files() == {f"{parent}.csv", f"{parent}.meta.json"}
    assert parent in _listed(client)


def test_without_delete_data_an_unsaved_file_is_left_alone(client):
    file_id = _upload(client, "?save=false")
    response = client.delete(f"/api/data/datasets/{file_id}")
    assert response.status_code == 404
    assert _files() == {f"{file_id}.csv"}


def test_an_unknown_id_is_404_and_an_unsafe_id_is_400(client):
    keep = _upload(client, "?save=false")
    assert (
        client.delete("/api/data/datasets/no-such-file", params={"delete_data": "true"}).status_code
        == 404
    )
    assert (
        client.delete(
            "/api/data/datasets/..%5C..%5Csecret", params={"delete_data": "true"}
        ).status_code
        == 400
    )
    assert _files() == {f"{keep}.csv"}


def test_a_saved_dataset_is_deleted_as_before(client):
    file_id = _upload(client)
    assert _files() == {f"{file_id}.csv", f"{file_id}.meta.json"}

    only_listing = client.delete(f"/api/data/datasets/{file_id}")
    assert only_listing.status_code == 200
    assert only_listing.json()["data_deleted"] is False
    assert _files() == {f"{file_id}.csv"}

    # The data file left behind by that call is the same kind of orphan.
    data_too = client.delete(f"/api/data/datasets/{file_id}", params={"delete_data": "true"})
    assert data_too.status_code == 200
    assert _files() == set()
