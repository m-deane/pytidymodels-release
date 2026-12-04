"""Filtered-dataset derivation and Save as copies (R1, R5)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from services.dataset_filter import derive_dataframe  # noqa: E402


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-01-01", "2024-01-08", "2024-01-08", "2024-01-08"],
            "region": ["North", "South", "West", "North", "South", "West"],
            "sales": [10, 12, 9, 11, 13, 8],
            "price": [1.2, 1.3, 1.1, 1.2, 1.4, 1.0],
            "promo": [0, 1, 0, 0, 1, 0],
        }
    )


def test_derive_dataframe_drops_group_and_column():
    out = derive_dataframe(
        _panel(),
        drop_columns=["promo"],
        group_column="region",
        drop_groups=["West"],
    )
    assert list(out.columns) == ["date", "region", "sales", "price"]
    assert set(out["region"]) == {"North", "South"}
    assert len(out) == 4


def test_derive_dataframe_keeps_rows_when_no_groups_are_dropped():
    out = derive_dataframe(_panel(), drop_columns=["promo"])
    assert len(out) == 6
    assert "promo" not in out.columns


def test_derive_dataframe_rejects_an_empty_result():
    with pytest.raises(ValueError, match="every row"):
        derive_dataframe(_panel(), group_column="region", drop_groups=["North", "South", "West"])


def test_derive_route_and_save_as_round_trip(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from config import settings
    import api.routes.data as data_routes
    from main import app

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    data_routes._data_cache.clear()

    parent_id = str(uuid.uuid4())
    frame = _panel()
    frame.to_csv(tmp_path / "{0}.csv".format(parent_id), index=False)
    data_routes._cache_set(parent_id, frame)
    (tmp_path / "{0}.meta.json".format(parent_id)).write_text(
        '{"file_id": "%s", "name": "panel.csv", "original_filename": "panel.csv", '
        '"saved_at": "2026-01-01T00:00:00Z", "rows": 6, "columns": 5, '
        '"column_names": ["date", "region", "sales", "price", "promo"], "file_size_bytes": 1}'
        % parent_id
    )

    client = TestClient(app)
    derived = client.post(
        "/api/data/datasets/derive",
        json={
            "file_id": parent_id,
            "drop_columns": ["promo"],
            "group_column": "region",
            "drop_groups": ["West"],
        },
    )
    assert derived.status_code == 200, derived.text
    body = derived.json()
    assert body["rows"] == 4
    assert "promo" not in [column["name"] for column in body["columns"]]
    assert {row["region"] for row in body["preview"]} == {"North", "South"}

    roles = [
        {"column": "date", "role": "date"},
        {"column": "region", "role": "group"},
        {"column": "sales", "role": "outcome"},
        {"column": "price", "role": "predictor"},
    ]
    saved = client.post(
        "/api/data/datasets/save",
        json={
            "file_id": body["file_id"],
            "name": "sales_north_south",
            "save_as": True,
            "column_roles": roles,
        },
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["name"] == "sales_north_south"
    assert saved.json()["column_roles"] == roles
    assert saved.json()["file_id"] != body["file_id"]

    listed = client.get("/api/data/datasets")
    assert listed.status_code == 200
    names = {item["name"]: item for item in listed.json()}
    assert names["sales_north_south"]["column_roles"] == roles

    duplicate = client.post(
        "/api/data/datasets/save",
        json={"file_id": body["file_id"], "name": "sales_north_south", "save_as": True},
    )
    assert duplicate.status_code == 409

    loaded = client.post("/api/data/datasets/{0}/load".format(saved.json()["file_id"]))
    assert loaded.status_code == 200
    assert loaded.json()["column_roles"] == roles
    assert loaded.json()["rows"] == 4
