"""Acceptance tests for the bundled default datasets sourced from ``_md/__data``.

These four CSVs (preem, refinery margins, JODI crude production, JODI refinery
intake) ship inside ``react-dashboard/backend/sample_data`` so they are always
available to load in the dashboard — locally and on the deployed HuggingFace
Space (the deploy ships ``react-dashboard/backend/**``).

The tests assert the datasets are:
  1. present on disk,
  2. advertised by ``GET /api/data/sample-datasets`` with sane config hints, and
  3. loadable via ``POST /api/data/sample-datasets/{name}/load`` (real rows/cols).
"""

import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

# name -> (default_outcome, default_date, default_group, has_groups)
DEFAULT_DATASETS = {
    "preem": ("target", "date", None, False),
    "refinery_margins": ("refinery_kbd", "date", "country", True),
    "jodi_crude_production": ("value", "date", "country", True),
    "jodi_refinery_production": ("value", "date", "country", True),
}


@pytest.fixture
def client():
    return TestClient(app)


@pytest.mark.parametrize("name", list(DEFAULT_DATASETS))
def test_default_dataset_file_present(name):
    csv_path = backend_dir / "sample_data" / f"{name}.csv"
    assert csv_path.exists(), f"bundled dataset missing on disk: {csv_path}"


def test_sample_datasets_endpoint_advertises_defaults(client):
    resp = client.get("/api/data/sample-datasets")
    assert resp.status_code == 200
    listed = {d["name"]: d for d in resp.json()}

    for name, (outcome, date, group, has_groups) in DEFAULT_DATASETS.items():
        assert name in listed, f"{name} not advertised by /sample-datasets"
        d = listed[name]
        assert d["default_outcome"] == outcome
        assert d["default_date"] == date
        assert d["default_group"] == group
        assert d["has_groups"] is has_groups
        assert d["rows"] > 0
        assert d["columns"] > 0


@pytest.mark.parametrize("name", list(DEFAULT_DATASETS))
def test_default_dataset_loads_real_data(client, name):
    outcome, date, group, _ = DEFAULT_DATASETS[name]
    resp = client.post(f"/api/data/sample-datasets/{name}/load")
    assert resp.status_code == 200, resp.text
    payload = resp.json()

    assert payload["filename"] == f"{name}.csv"
    assert payload["rows"] > 0
    assert payload["file_id"]

    col_names = {c["name"] for c in payload["columns"]}
    # The configured role columns must actually exist in the loaded frame.
    assert outcome in col_names
    assert date in col_names
    if group is not None:
        assert group in col_names

    # Preview is real data (non-empty) and the date column parsed to datetime.
    assert len(payload["preview"]) > 0
    date_col = next(c for c in payload["columns"] if c["name"] == date)
    assert "datetime" in date_col["dtype"]
