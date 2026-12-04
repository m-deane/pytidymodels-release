"""The server's sample listing and the files in ``backend/sample_data`` agree.

``GET /api/data/sample-datasets`` is the only catalogue of bundled datasets.
Every CSV in ``backend/sample_data`` has to be advertised by it, every
advertised name has to have a file, and the two datasets copied from
``_md/__data`` have to stay byte-identical to their sources.
"""

from __future__ import annotations

import filecmp
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

DASHBOARD = Path(__file__).resolve().parents[1]
REPO = DASHBOARD.parent
BACKEND = DASHBOARD / "backend"
SAMPLE_DIR = BACKEND / "sample_data"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402

COPIED_FROM_REPO = {
    "european_gas_demand.csv": "european_gas_demand_weather_data.csv",
    "commodity_futures.csv": "all_commodities_futures_collection.csv",
}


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
def listing(client) -> list[dict]:
    response = client.get("/api/data/sample-datasets")
    assert response.status_code == 200, response.text
    return response.json()


def test_every_bundled_file_is_advertised_and_every_name_has_a_file(listing):
    on_disk = sorted(path.stem for path in SAMPLE_DIR.glob("*.csv"))
    advertised = sorted(entry["name"] for entry in listing)
    assert on_disk, f"no CSV files under {SAMPLE_DIR}"
    assert advertised == on_disk


def test_listing_reports_the_real_shape_of_each_file(listing):
    for entry in listing:
        frame = pd.read_csv(SAMPLE_DIR / f"{entry['name']}.csv")
        assert entry["rows"] == len(frame), entry["name"]
        assert entry["columns"] == frame.shape[1], entry["name"]


@pytest.mark.parametrize("bundled, source", sorted(COPIED_FROM_REPO.items()))
def test_copied_datasets_match_their_repository_source(bundled, source):
    assert filecmp.cmp(SAMPLE_DIR / bundled, REPO / "_md" / "__data" / source, shallow=False)


@pytest.mark.parametrize(
    "name, outcome, group",
    [
        ("european_gas_demand", "gas_demand", "country"),
        ("commodity_futures", "close", "commodity"),
    ],
)
def test_panel_samples_carry_role_hints(listing, name, outcome, group):
    entry = next(item for item in listing if item["name"] == name)
    assert entry["default_outcome"] == outcome
    assert entry["default_date"] == "date"
    assert entry["default_group"] == group
    assert entry["has_groups"] is True


def test_legacy_listing_is_gone_and_the_alias_load_still_works(client):
    assert client.get("/api/data/samples").status_code == 404
    response = client.post("/api/data/samples/air_passengers/load")
    assert response.status_code == 200, response.text
    assert response.json()["filename"] == "airpassengers.csv"
