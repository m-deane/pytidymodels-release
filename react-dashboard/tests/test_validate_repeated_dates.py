"""The validate route reports observation dates that sit on more than one row.

A file whose dates repeat is a panel or a table of revisions. Read as one
series, every repeat is fitted as a separate observation, and the route used
to answer ``overall_status: "pass"`` for it. The warning goes away once the
group or vintage column that separates the rows is named. The real app and
the real upload route run here.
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


def _upload(client, frame: pd.DataFrame) -> str:
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    response = client.post(
        "/api/data/upload?save=false",
        files={"file": ("table.csv", buf.getvalue().encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return response.json()["file_id"]


def _repeated(client, file_id: str, **params) -> list:
    response = client.get(f"/api/data/validate/{file_id}", params=params)
    assert response.status_code == 200, response.text
    body = response.json()
    found = [w for w in body["warnings"] if w["category"] == "repeated_dates"]
    if found:
        assert body["overall_status"] != "pass"
    return found


def _revisions() -> pd.DataFrame:
    """Two observation dates, each published twice (the e2e vintage fixture)."""
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01", "2024-06-01", "2024-06-01"],
            "as_of_date": ["2024-01-01", "2024-03-01", "2024-06-01", "2024-08-01"],
            "region": ["North"] * 4,
            "sales": [10, 11, 14, 15],
            "price": [1.0, 1.0, 1.4, 1.4],
        }
    )


def _panel() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=6, freq="MS").strftime("%Y-%m-%d")
    rows = [
        {"date": day, "store": store, "sales": 10.0 + i + offset}
        for offset, store in enumerate(["a", "b", "c"])
        for i, day in enumerate(dates)
    ]
    return pd.DataFrame(rows)


def test_repeated_dates_with_no_group_or_vintage_are_reported(client):
    file_id = _upload(client, _revisions())
    found = _repeated(client, file_id, target="sales", date="date")
    assert len(found) == 1
    warning = found[0]
    assert warning["severity"] == "warning"
    assert warning["column"] == "date"
    assert warning["message"] == "2 observation dates appear on more than one row (4 rows)"
    assert "group column" in warning["detail"]
    assert "vintage column" in warning["detail"]


def test_vintage_column_that_separates_the_rows_clears_the_warning(client):
    file_id = _upload(client, _revisions())
    assert _repeated(client, file_id, target="sales", date="date", vintage="as_of_date") == []


def test_group_column_that_does_not_separate_the_rows_still_warns(client):
    file_id = _upload(client, _revisions())
    found = _repeated(client, file_id, target="sales", date="date", group="region")
    assert len(found) == 1
    assert "within the same group" in found[0]["message"]
    assert "vintage column" in found[0]["detail"]


def test_panel_warns_until_its_group_column_is_named(client):
    file_id = _upload(client, _panel())
    found = _repeated(client, file_id, target="sales", date="date")
    assert len(found) == 1
    assert found[0]["message"] == "6 observation dates appear on more than one row (18 rows)"
    assert _repeated(client, file_id, target="sales", date="date", group="store") == []


def test_single_series_with_unique_dates_is_not_warned(client):
    frame = _panel()
    file_id = _upload(client, frame[frame["store"] == "a"])
    assert _repeated(client, file_id, target="sales", date="date") == []
    # No date column chosen: the check has nothing to compare.
    assert _repeated(client, file_id, target="sales") == []
