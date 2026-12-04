"""Explore returns every row of a file, and as-of panels are point-in-time snapshots.

Data: the dashboard's own JODI sample (13,121 rows) and the GDIST generator
(`_md/__data/generate_gdist_fvm_synthetic.py`) turned into a vintage table the
way the Explore acceptance checks build it.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from py_backtest.vintage_utils import create_vintage_data  # noqa: E402
from services.as_of import apply_as_of  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
JODI = backend_dir / "sample_data" / "jodi_crude_production.csv"
GDIST_GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"

FEATURES = ["brent", "diesel_crack", "crude_inventory_days", "refinery_utilization", "demand_index"]
TARGET = "target_gasoil_spread_m2m3"


def _gdist_vintages() -> pd.DataFrame:
    """One GDIST plant as a vintage table: 48 months, two vintages each."""
    spec = importlib.util.spec_from_file_location("gdist_gen", GDIST_GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    daily = gen.generate_synthetic_data(n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01")
    plant = daily[daily["group"] == "GOE_NW"].copy()
    plant["date"] = plant["date"].dt.to_period("M").dt.to_timestamp()
    monthly = plant.groupby("date")[FEATURES + [TARGET]].mean().reset_index()
    table = create_vintage_data(
        monthly,
        date_column="date",
        n_revisions=2,
        revision_std=0.02,
        revision_lag="1 month",
        seed=42,
    )
    table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from config import settings
    import api.routes.data as data_routes
    from main import app

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    data_routes._data_cache.clear()
    yield TestClient(app)
    data_routes._data_cache.clear()


def _store(tmp_path, frame: pd.DataFrame) -> str:
    """Write the frame as an uploaded CSV; the route loads it from disk."""
    file_id = str(uuid.uuid4())
    frame.to_csv(tmp_path / "{0}.csv".format(file_id), index=False)
    return file_id


@pytest.fixture()
def gdist(client, tmp_path):
    table = _gdist_vintages()
    return _store(tmp_path, table), table


# ---------------------------------------------------------------------------
# Whole-file rows
# ---------------------------------------------------------------------------


def test_explore_returns_every_row_of_the_jodi_sample(client, tmp_path):
    import api.routes.data as data_routes

    raw = pd.read_csv(JODI)
    assert len(raw) == 13121
    file_id = _store(tmp_path, raw)

    response = client.get("/api/data/explore/{0}".format(file_id))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == 13121
    assert len(body["data"]) == 13121
    dates = sorted(row["date"] for row in body["data"])
    assert dates[0] == "2002-01-01T00:00:00"
    assert dates[-1] == "2024-06-01T00:00:00"

    # Serialising the rows did not write to the cached frame.
    cached = data_routes._data_cache[file_id]
    before = cached.dtypes.astype(str).to_dict()
    assert before["date"].startswith("datetime64")
    again = client.get("/api/data/explore/{0}".format(file_id))
    assert again.json()["rows"] == 13121
    assert data_routes._data_cache[file_id].dtypes.astype(str).to_dict() == before
    assert pd.api.types.is_datetime64_any_dtype(data_routes._data_cache[file_id]["date"])


def test_explore_ignores_the_removed_row_cap_parameter(client, tmp_path):
    file_id = _store(tmp_path, pd.read_csv(JODI))
    response = client.get("/api/data/explore/{0}".format(file_id), params={"max_rows": 100})
    assert response.status_code == 200
    assert response.json()["rows"] == 13121


def test_explore_sends_a_missing_cell_as_null_not_zero(client, tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=4, freq="MS"),
            "a": [1.0, np.nan, 0.0, 4.0],
            "label": ["x", None, "z", "w"],
        }
    )
    file_id = _store(tmp_path, frame)
    rows = client.get("/api/data/explore/{0}".format(file_id)).json()["data"]
    assert [row["a"] for row in rows] == [1.0, None, 0.0, 4.0]
    assert [row["label"] for row in rows] == ["x", None, "z", "w"]
    assert rows[0]["date"] == "2024-01-01T00:00:00"


def test_explore_group_filter_still_applies(client, tmp_path):
    raw = pd.read_csv(JODI)
    file_id = _store(tmp_path, raw)
    response = client.get(
        "/api/data/explore/{0}".format(file_id), params={"group_col": "country", "groups": "Algeria,Norway"}
    )
    body = response.json()
    assert body["rows"] == int(raw["country"].isin(["Algeria", "Norway"]).sum())
    assert {row["country"] for row in body["data"]} == {"Algeria", "Norway"}

    missing = client.get(
        "/api/data/explore/{0}".format(file_id), params={"group_col": "nope", "groups": "Algeria"}
    )
    assert missing.status_code == 400


# ---------------------------------------------------------------------------
# As-of panels
# ---------------------------------------------------------------------------

PANEL_PARAMS = {"vintage_column": "as_of_date", "date_column": "date"}


def test_gdist_vintage_table_shape(gdist):
    _file_id, table = gdist
    assert len(table) == 96
    assert table["date"].nunique() == 48
    assert not table.isna().any().any()


def test_as_of_panels_are_evenly_spaced_point_in_time_snapshots(client, gdist):
    file_id, table = gdist
    vintage_days = sorted(pd.to_datetime(table["as_of_date"]).dt.normalize().unique())

    response = client.get(
        "/api/data/explore/{0}/as-of-panels".format(file_id),
        params={**PANEL_PARAMS, "columns": list(table.columns)},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["vintage_column"] == "as_of_date"
    assert body["as_of_dates_total"] == len(vintage_days)

    panels = body["panels"]
    assert len(panels) == 6
    days = [panel["as_of_date"] for panel in panels]
    assert days == sorted(set(days))
    assert days[-1] == str(pd.Timestamp(vintage_days[-1]).date())

    for panel in panels:
        day = panel["as_of_date"]
        spec = {"vintage_column": "as_of_date", "as_of_date": day, "selection": "latest"}
        expected, _meta = apply_as_of(table, spec, date_column="date")
        assert panel["rows"] == len(expected) == len(panel["data"])
        # One row per observation month, none published after the panel date.
        months = [row["date"] for row in panel["data"]]
        assert len(months) == len(set(months))
        assert max(row["as_of_date"] for row in panel["data"])[:10] <= day

        explore = client.get(
            "/api/data/explore/{0}".format(file_id),
            params={**PANEL_PARAMS, "as_of_date": day, "as_of_selection": "latest"},
        )
        assert explore.json()["rows"] == panel["rows"]
        assert explore.json()["data"] == panel["data"]

    # Later snapshots know at least as many months as earlier ones.
    counts = [panel["rows"] for panel in panels]
    assert counts == sorted(counts)
    assert counts[-1] == 48


def test_as_of_date_caps_the_panel_dates(client, gdist):
    file_id, table = gdist
    cutoff = "2022-06-15"
    known = sorted(
        day for day in pd.to_datetime(table["as_of_date"]).dt.normalize().unique() if day <= pd.Timestamp(cutoff)
    )
    response = client.get(
        "/api/data/explore/{0}/as-of-panels".format(file_id), params={**PANEL_PARAMS, "as_of_date": cutoff, "columns": ["brent"]}
    )
    body = response.json()
    assert body["as_of_dates_total"] == len(known)
    days = [panel["as_of_date"] for panel in body["panels"]]
    assert all(day <= cutoff for day in days)
    assert days[-1] == str(pd.Timestamp(known[-1]).date())


def test_panel_count_is_bounded_and_fewer_days_gives_all(client, gdist, tmp_path):
    file_id, table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    for bad in (1, 13, 0):
        assert client.get(route, params={**PANEL_PARAMS, "panels": bad, "columns": ["brent"]}).status_code == 422
    for count in (2, 12):
        body = client.get(route, params={**PANEL_PARAMS, "panels": count, "columns": ["brent"]}).json()
        assert len(body["panels"]) == count

    # Three vintage days and six panels asked for: all three are returned.
    days = sorted(pd.to_datetime(table["as_of_date"]).dt.normalize().unique())[:3]
    small = table[pd.to_datetime(table["as_of_date"]).isin(days)]
    small_id = _store(tmp_path, small)
    body = client.get(
        "/api/data/explore/{0}/as-of-panels".format(small_id), params={**PANEL_PARAMS, "columns": ["brent"]}
    ).json()
    assert [panel["as_of_date"] for panel in body["panels"]] == [str(pd.Timestamp(day).date()) for day in days]
    assert body["as_of_dates_total"] == 3


def test_exact_selection_keeps_only_rows_published_on_the_panel_day(client, gdist):
    file_id, _table = gdist
    body = client.get(
        "/api/data/explore/{0}/as-of-panels".format(file_id),
        params={**PANEL_PARAMS, "as_of_selection": "exact", "columns": ["as_of_date"]},
    ).json()
    for panel in body["panels"]:
        assert {row["as_of_date"][:10] for row in panel["data"]} == {panel["as_of_date"]}


def test_unknown_columns_are_a_400(client, gdist):
    file_id, _table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    bad_date = client.get(route, params={"vintage_column": "as_of_date", "date_column": "nope", "columns": ["brent"]})
    assert bad_date.status_code == 400
    assert "Date column not found" in bad_date.json()["detail"]
    bad_vintage = client.get(route, params={"vintage_column": "nope", "date_column": "date", "columns": ["brent"]})
    assert bad_vintage.status_code == 400
    assert "Vintage column not found" in bad_vintage.json()["detail"]
    assert client.get(route, params={"date_column": "date"}).status_code == 422


def test_columns_keeps_only_the_named_columns_in_each_snapshot(client, gdist):
    file_id, table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    full = client.get(route, params={**PANEL_PARAMS, "columns": list(table.columns)}).json()
    wanted = ["brent", TARGET]
    response = client.get(route, params={**PANEL_PARAMS, "columns": wanted})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["as_of_dates_total"] == full["as_of_dates_total"]
    assert [panel["as_of_date"] for panel in body["panels"]] == [panel["as_of_date"] for panel in full["panels"]]
    for panel, whole in zip(body["panels"], full["panels"]):
        assert panel["rows"] == whole["rows"] == len(panel["data"])
        for row in panel["data"]:
            assert set(row) == set(wanted)
        # Same rows, same order, same values as the unprojected snapshot.
        assert panel["data"] == [{name: row[name] for name in wanted} for row in whole["data"]]
    # The vintage and date columns drive the selection without being returned.
    assert "as_of_date" not in body["panels"][-1]["data"][0]
    assert "date" not in body["panels"][-1]["data"][0]

    # Asked for, the selection columns come back too, as the same text.
    dated = client.get(route, params={**PANEL_PARAMS, "columns": ["date", "as_of_date", "brent"]}).json()
    for panel, whole in zip(dated["panels"], full["panels"]):
        assert panel["data"] == [
            {name: row[name] for name in ("date", "as_of_date", "brent")} for row in whole["data"]
        ]

    # Exact selection projects the same way.
    exact_params = {**PANEL_PARAMS, "as_of_selection": "exact"}
    exact_full = client.get(route, params={**exact_params, "columns": list(table.columns)}).json()
    exact = client.get(route, params={**exact_params, "columns": wanted}).json()
    for panel, whole in zip(exact["panels"], exact_full["panels"]):
        assert panel["data"] == [{name: row[name] for name in wanted} for row in whole["data"]]


def test_columns_with_series_and_group_filter_on_columns_not_returned(client, tmp_path):
    """Two plants: the series column and the group filter column are not requested."""
    spec = importlib.util.spec_from_file_location("gdist_gen", GDIST_GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    daily = gen.generate_synthetic_data(n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01")
    daily["date"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    parts = []
    for plant, rows in daily.groupby("group"):
        monthly = rows.groupby("date")[FEATURES + [TARGET]].mean().reset_index()
        vintages = create_vintage_data(
            monthly, date_column="date", n_revisions=2, revision_std=0.02, revision_lag="1 month", seed=42
        )
        vintages["group"] = plant
        parts.append(vintages)
    table = pd.concat(parts, ignore_index=True)
    plants = sorted(table["group"].unique())
    assert len(plants) == 2
    file_id = _store(tmp_path, table)

    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    params = {**PANEL_PARAMS, "group_column": "group", "group_col": "group", "groups": plants[0]}
    full = client.get(route, params={**params, "columns": list(table.columns)}).json()
    body = client.get(route, params={**params, "columns": ["brent", "demand_index"]}).json()
    assert len(body["panels"]) == len(full["panels"]) == 6
    for panel, whole in zip(body["panels"], full["panels"]):
        assert {row["group"] for row in whole["data"]} == {plants[0]}
        assert panel["rows"] == whole["rows"] > 0
        assert panel["data"] == [
            {"brent": row["brent"], "demand_index": row["demand_index"]} for row in whole["data"]
        ]


def test_an_unknown_requested_column_is_a_400_naming_it(client, gdist):
    file_id, _table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    response = client.get(route, params={**PANEL_PARAMS, "columns": ["brent", "nope", "also_nope"]})
    assert response.status_code == 400
    assert response.json()["detail"] == "Columns not found: nope, also_nope"


def test_columns_are_required(client, gdist):
    """A snapshot can hold most of the file, so the caller must name what it plots."""
    file_id, _table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    assert client.get(route, params=PANEL_PARAMS).status_code == 422
    assert client.get(route, params={**PANEL_PARAMS, "columns": []}).status_code == 422
    every = client.get(route, params={**PANEL_PARAMS, "columns": list(_table.columns)}).json()
    for panel in every["panels"]:
        for row in panel["data"]:
            assert list(row) == list(_table.columns)


def test_columns_does_not_narrow_the_cached_upload(client, gdist):
    import api.routes.data as data_routes

    file_id, table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    assert client.get(route, params={**PANEL_PARAMS, "columns": ["brent"]}).status_code == 200
    assert list(data_routes._data_cache[file_id].columns) == list(table.columns)


def test_spaced_days_always_include_the_latest():
    from api.routes.data import _spaced_as_of_days

    days = list(pd.date_range("2024-01-01", periods=80, freq="D"))
    picked = _spaced_as_of_days(days, 6)
    assert len(picked) == 6
    assert picked[-1] == days[-1]
    assert picked == sorted(picked)
    gaps = {(b - a).days for a, b in zip(picked, picked[1:])}
    assert gaps <= {13, 14}
    assert _spaced_as_of_days(days[:4], 6) == days[:4]
    assert _spaced_as_of_days([], 6) == []


def test_panels_above_the_cell_limit_are_a_422(client, gdist, monkeypatch):
    """EXPLORE_AS_OF_MAX_CELLS bounds the snapshot cells one request holds in memory."""
    from config import settings

    file_id, table = gdist
    route = "/api/data/explore/{0}/as-of-panels".format(file_id)
    every = {**PANEL_PARAMS, "columns": list(table.columns), "panels": 12}
    full = client.get(route, params=every)
    assert full.status_code == 200
    cells = sum(p["rows"] for p in full.json()["panels"]) * len(table.columns)

    monkeypatch.setattr(settings, "EXPLORE_AS_OF_MAX_CELLS", cells - 1)
    refused = client.get(route, params=every)
    assert refused.status_code == 422
    assert "fewer panels or fewer columns" in refused.json()["detail"]
    # The same panels on one column fit, so a narrow request still works.
    narrow = client.get(route, params={**every, "columns": ["brent"]})
    assert narrow.status_code == 200

    monkeypatch.setattr(settings, "EXPLORE_AS_OF_MAX_CELLS", cells)
    assert client.get(route, params=every).status_code == 200
    monkeypatch.setattr(settings, "EXPLORE_AS_OF_MAX_CELLS", 0)
    assert client.get(route, params=every).status_code == 200


def test_the_default_cell_limit_is_five_million():
    from config import settings

    assert settings.EXPLORE_AS_OF_MAX_CELLS == 5_000_000
