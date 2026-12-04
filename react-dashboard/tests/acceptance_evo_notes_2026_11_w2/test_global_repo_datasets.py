"""G2: the repository's own datasets are loadable in the dashboard.

``_md/__data`` holds the CSV datasets the project's examples use. Four of them
(preem, refinery margins, JODI crude production, JODI refinery intake) are
bundled in ``react-dashboard/backend/sample_data`` and advertised by
``GET /api/data/sample-datasets``. The other two were never bundled:

* ``_md/__data/european_gas_demand_weather_data.csv`` (daily gas demand with
  temperature and wind speed by country), and
* ``_md/__data/all_commodities_futures_collection.csv`` (daily futures prices
  by commodity).

A dataset counts as available when some advertised sample loads with the same
column names and the same number of rows as the repository file, and its file
ships inside ``backend/sample_data`` (the folder the deployed Space receives).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

DASHBOARD = Path(__file__).resolve().parents[2]
REPO = DASHBOARD.parent
BACKEND = DASHBOARD / "backend"
REPO_DATA = REPO / "_md" / "__data"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402

REPO_CSVS = sorted(REPO_DATA.glob("*.csv"))


def _signature(csv_path: Path) -> tuple[int, tuple[str, ...]]:
    """Row count and column names of a repository CSV (a leading BOM is ignored)."""
    columns = tuple(pd.read_csv(csv_path, nrows=0, encoding="utf-8-sig").columns)
    rows = len(pd.read_csv(csv_path, usecols=[0], encoding="utf-8-sig"))
    return rows, columns


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    upload_dir = tmp_path_factory.mktemp("uploads")
    original = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = upload_dir
    data_routes._data_cache.clear()
    app = FastAPI()
    app.include_router(data_routes.router, prefix="/api/data")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.clear()
        settings.UPLOAD_DIR = original


@pytest.fixture(scope="module")
def advertised(client) -> dict[str, dict]:
    """Every advertised sample dataset, loaded once: name -> listing + loaded shape."""
    listing = client.get("/api/data/sample-datasets")
    assert listing.status_code == 200, listing.text
    loaded: dict[str, dict] = {}
    for entry in listing.json():
        response = client.post(f"/api/data/sample-datasets/{entry['name']}/load")
        assert response.status_code == 200, f"{entry['name']}: {response.text}"
        payload = response.json()
        loaded[entry["name"]] = {
            "listing": entry,
            "rows": payload["rows"],
            "columns": tuple(column["name"] for column in payload["columns"]),
        }
    return loaded


def test_repository_has_csv_datasets():
    assert REPO_CSVS, f"no CSV datasets found under {REPO_DATA}"


@pytest.mark.parametrize("csv_path", REPO_CSVS, ids=lambda p: p.name)
def test_repository_dataset_is_a_loadable_sample(csv_path, advertised):
    rows, columns = _signature(csv_path)
    matches = [
        name
        for name, sample in advertised.items()
        if sample["rows"] == rows and sample["columns"] == columns
    ]
    assert matches, (
        f"{csv_path.relative_to(REPO)} ({rows} rows, {len(columns)} columns) is not "
        f"offered by /api/data/sample-datasets; advertised: {sorted(advertised)}"
    )
    # The deployed Space only receives react-dashboard/backend/**.
    shipped = [name for name in matches if list((BACKEND / "sample_data").glob(f"{name}.*"))]
    assert shipped, f"{matches} has no file in backend/sample_data"


def test_legacy_samples_listing_names_only_loadable_datasets(client):
    """``GET /api/data/samples`` listed retail_sales and energy_demand, which have
    no file and answer 404 on load. The listing may also be removed outright."""
    listing = client.get("/api/data/samples")
    if listing.status_code == 404:
        return
    assert listing.status_code == 200, listing.text
    refused = {}
    for entry in listing.json():
        response = client.post(f"/api/data/samples/{entry['name']}/load")
        if response.status_code != 200:
            refused[entry["name"]] = response.status_code
    assert not refused, f"listed by /api/data/samples but not loadable: {refused}"


def test_every_advertised_sample_has_role_hints_that_exist(advertised):
    for name, sample in advertised.items():
        listing = sample["listing"]
        assert listing["default_outcome"] in sample["columns"], name
        for hint in ("default_date", "default_group"):
            if listing.get(hint) is not None:
                assert listing[hint] in sample["columns"], f"{name}: {hint}"
        assert listing["has_groups"] is (listing.get("default_group") is not None), name
        assert listing["rows"] == sample["rows"], name
        assert listing["columns"] == len(sample["columns"]), name
