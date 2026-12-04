"""Regression test for the deprecated ``/api/data/samples/{name}/load`` alias route.

Bug: the route's hard-coded ``name_map`` used to substitute semantically
unrelated datasets for names with no real bundled CSV -- e.g.
"walmart_sales" (weekly retail sales) silently returned Boston Housing data
(columns crim,zn,indus,...,medv), and "energy_demand" (hourly energy
consumption) silently returned Air Passengers data. Callers had no way to
tell the returned data didn't match the requested dataset.

The fix: only a genuine filename-convention rename ("air_passengers" ->
"airpassengers", same underlying data) stays in the map. Names with no real
backing CSV now 404 honestly instead of returning an unrelated dataset.
"""

import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

# Boston Housing's real columns -- must NEVER come back for a request for
# "walmart_sales" or "energy_demand".
BOSTON_HOUSING_COLUMNS = {"crim", "zn", "indus", "nox", "rm", "age", "dis", "tax", "ptratio", "lstat", "medv"}
AIR_PASSENGERS_COLUMNS = {"date", "passengers"}


@pytest.fixture
def client():
    return TestClient(app)


def test_air_passengers_alias_returns_matching_data(client):
    """The one legitimate alias: same data, just a filename-convention rename."""
    resp = client.post("/api/data/samples/air_passengers/load")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    col_names = {c["name"] for c in payload["columns"]}
    assert col_names == AIR_PASSENGERS_COLUMNS
    assert payload["filename"] == "airpassengers.csv"


@pytest.mark.parametrize("name", ["walmart_sales", "energy_demand", "retail_sales"])
def test_unmatched_sample_name_404s_instead_of_substituting_wrong_dataset(client, name):
    """Names with no real bundled CSV must 404, never silently return an
    unrelated dataset's data (the original bug)."""
    resp = client.post(f"/api/data/samples/{name}/load")
    assert resp.status_code == 404, (
        f"expected honest 404 for '{name}' (no matching sample_data/*.csv); "
        f"got {resp.status_code}: {resp.text}"
    )
    # Specifically guard against the historical wrong-substitution regression:
    # a 200 with Boston Housing's or Air Passengers' columns under a different name.
    if resp.status_code == 200:
        col_names = {c["name"] for c in resp.json()["columns"]}
        assert col_names != BOSTON_HOUSING_COLUMNS
        assert col_names != AIR_PASSENGERS_COLUMNS


@pytest.mark.parametrize("name", ["rossmann_store", "m5_sales"])
def test_no_backing_file_sample_name_404s(client, name):
    """Catalog entries with no bundled CSV at all must 404 (unchanged, but
    verified so the alias map is never re-extended to fabricate a match)."""
    resp = client.post(f"/api/data/samples/{name}/load")
    assert resp.status_code == 404
