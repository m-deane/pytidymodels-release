"""/api/signals/samples: the bundled sample tables download and run as documented.

Nothing is stubbed: the tables are fetched from the route, uploaded back
through the normal upload route, registered with the settings the route names
and run through the real per-forecast-date refit.
"""

import io
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "backend"))

TABLES = ("fundamentals", "forwards", "settlements")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("signals_samples_backend")
    for name in ("UPLOAD_DIR", "RESULTS_DIR", "WORKFLOWS_DIR"):
        os.environ[name] = str(root / name.lower())
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as test_client:
        yield test_client


def test_listing_names_three_tables_and_the_settings_to_run_them_with(client):
    body = client.get("/api/signals/samples").json()
    assert body["synthetic"] is True
    assert [t["key"] for t in body["tables"]] == list(TABLES)
    assert body["target"] == "gasoil_spread_m2_m3"
    assert len(body["drivers"]) == 3
    assert body["product_type"] == "spread"


def test_each_table_downloads_as_csv_with_the_listed_columns(client):
    listed = {t["key"]: t for t in client.get("/api/signals/samples").json()["tables"]}
    for key in TABLES:
        response = client.get(f"/api/signals/samples/{key}")
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/csv")
        assert listed[key]["filename"] in response.headers["content-disposition"]
        frame = pd.read_csv(io.BytesIO(response.content))
        assert list(frame.columns) == listed[key]["columns"]
        assert len(frame) > 0


def test_fundamentals_hold_the_named_target_and_drivers(client):
    settings = client.get("/api/signals/samples").json()
    frame = pd.read_csv(io.BytesIO(client.get("/api/signals/samples/fundamentals").content))
    assert set(frame["variable"]) == {settings["target"], *settings["drivers"]}


@pytest.mark.parametrize("name", ["other", "fundamentals.csv", "..%2Fpreem", "FUNDAMENTALS"])
def test_any_other_table_name_is_refused(client, name):
    response = client.get(f"/api/signals/samples/{name}")
    assert response.status_code in (404, 422)
    assert "Traceback" not in response.text


def test_the_samples_run_with_the_settings_the_route_names(client):
    settings = client.get("/api/signals/samples").json()
    ids = {}
    for key in TABLES:
        content = client.get(f"/api/signals/samples/{key}").content
        upload = client.post(
            "/api/data/upload", files={"file": (f"{key}.csv", content, "text/csv")}
        )
        assert upload.status_code == 200, upload.text
        ids[key] = upload.json()["file_id"]
    registered = client.post(
        "/api/signals/datasets",
        json={
            "fundamentals_file_id": ids["fundamentals"],
            "forwards_file_id": ids["forwards"],
            "settlements_file_id": ids["settlements"],
            "target": settings["target"],
            "drivers": settings["drivers"],
            "product_type": settings["product_type"],
        },
    )
    assert registered.status_code == 200, registered.text
    dataset = registered.json()
    # The page's default is the last 24 forecast dates.
    assert len(dataset["forecast_dates"]) >= 24
    started = client.post(
        "/api/signals/run", json={"dataset_id": dataset["dataset_id"], "n_forecast_dates": 24}
    )
    assert started.status_code == 200, started.text
    deadline = time.time() + 240
    while True:
        job = client.get(f"/api/signals/status/{started.json()['job_id']}").json()
        if job["status"] != "running":
            break
        assert time.time() < deadline, "the sample run did not finish"
        time.sleep(0.5)
    assert job["status"] == "completed", job
    assert job["result"]["n_complete_cohorts"] >= 10
