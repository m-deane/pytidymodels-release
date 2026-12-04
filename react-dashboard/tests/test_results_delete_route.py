"""DELETE /api/results/{job_id}: a run and everything it left behind.

Real runs on ``_md/__data/refinery_margins.csv`` (values untouched), written by
``execute_workflow_sync``, the function ``/api/workflow/run`` calls:

- ``STANDARD``: Denmark, ``linear_reg`` (result file, fitted workflows, test rows);
- ``NESTED``: Algeria and Denmark, one ``linear_reg`` per country (adds the
  nested fits file);
- ``KEPT``: a second Denmark run that every test must leave untouched.

The running-job case submits a real run through ``/api/workflow/run`` and
deletes it before it finishes.
"""

from __future__ import annotations

import sys
import time
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.whatif as whatif_mod  # noqa: E402
import api.routes.workflow as workflow_mod  # noqa: E402
from config import settings  # noqa: E402
from services import shap_on_demand  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)

STANDARD = "7a1b2c3d-0001-4e5f-8a9b-0c1d2e3f4a01"
NESTED = "7a1b2c3d-0001-4e5f-8a9b-0c1d2e3f4a02"
KEPT = "7a1b2c3d-0001-4e5f-8a9b-0c1d2e3f4a03"
DENMARK_FILE = "7a1b2c3d-0002-4e5f-8a9b-0c1d2e3f4a01"
PANEL_FILE = "7a1b2c3d-0002-4e5f-8a9b-0c1d2e3f4a02"

LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}
SLOW_FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 3000},
}


def _config(models: list, nested: bool, data_file_id: str) -> dict:
    roles = {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS}
    if nested:
        roles["group"] = "country"
    return {
        "data_file_id": data_file_id,
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": models,
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "nested" if nested else "standard",
            "per_group_prep": True,
        },
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


def _files(results_dir: Path, job_id: str) -> set:
    """Names of every file under ``results_dir`` that belongs to ``job_id``."""
    return {
        str(p.relative_to(results_dir))
        for p in results_dir.rglob("*")
        if p.is_file() and p.name.startswith(job_id)
    }


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Fresh results and uploads folders holding the three runs."""
    results_dir = tmp_path / "results"
    uploads = tmp_path / "uploads"
    results_dir.mkdir()
    uploads.mkdir()
    raw = pd.read_csv(DATA)
    denmark = uploads / f"{DENMARK_FILE}.csv"
    panel = uploads / f"{PANEL_FILE}.csv"
    raw[raw["country"] == "Denmark"].to_csv(denmark, index=False)
    raw[raw["country"].isin(["Algeria", "Denmark"])].to_csv(panel, index=False)

    execute_workflow_sync(
        str(denmark), _config([LINEAR], False, DENMARK_FILE), results_dir, STANDARD
    )
    execute_workflow_sync(str(panel), _config([LINEAR], True, PANEL_FILE), results_dir, NESTED)
    execute_workflow_sync(str(denmark), _config([LINEAR], False, DENMARK_FILE), results_dir, KEPT)

    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(settings, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
    monkeypatch.setattr(workflow_mod, "_JOBS_FILE", results_dir / "_jobs.json")
    for cache in (
        results_mod._results_cache,
        results_mod._outputs_index_cache,
        results_mod._shap_frame_cache,
        whatif_mod._fitted_wf_cache,
        shap_on_demand._cache,
    ):
        cache.clear()
    yield {"results": results_dir, "uploads": uploads}
    for cache in (
        results_mod._results_cache,
        results_mod._outputs_index_cache,
        results_mod._shap_frame_cache,
        whatif_mod._fitted_wf_cache,
        shap_on_demand._cache,
    ):
        cache.clear()


@pytest.fixture
def client(store):
    from main import app

    with TestClient(app) as test_client:
        yield test_client


def _listed(client) -> list:
    response = client.get("/api/experiments/runs")
    assert response.status_code == 200, response.text
    return [run["job_id"] for run in response.json()["runs"]]


def test_the_runs_wrote_the_artefacts_the_route_has_to_remove(store):
    results_dir = store["results"]
    assert _files(results_dir, STANDARD) == {
        f"{STANDARD}.json",
        f"{STANDARD}_fitted.pkl",
        f"{STANDARD}_testdata.parquet",
    }
    assert _files(results_dir, NESTED) == {
        f"{NESTED}.json",
        f"{NESTED}_fitted.pkl",
        f"{NESTED}_nested.pkl",
        f"{NESTED}_testdata.parquet",
    }


def test_delete_removes_the_result_its_artefacts_its_summary_and_its_caches(client, store):
    results_dir = store["results"]
    kept_before = {name: (results_dir / name).read_bytes() for name in _files(results_dir, KEPT)}

    # Fill what a session fills: the run-history summary, the results cache, the
    # derived outputs index and the What-If fitted cache.
    assert set(_listed(client)) == {STANDARD, NESTED, KEPT}
    assert client.get(f"/api/results/{STANDARD}").status_code == 200
    assert (
        client.get(f"/api/results/{STANDARD}/outputs", params={"split": "test"}).status_code == 200
    )
    assert whatif_mod._load_fitted_workflows(STANDARD)
    assert whatif_mod._load_fitted_workflows(KEPT)
    assert (results_dir / "_run_index" / f"{STANDARD}.json").is_file()
    assert STANDARD in results_mod._results_cache
    assert STANDARD in results_mod._outputs_index_cache
    assert STANDARD in whatif_mod._fitted_wf_cache

    response = client.delete(f"/api/results/{STANDARD}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["job_id"] == STANDARD
    assert body["status"] == "deleted"
    assert sorted(body["removed"]) == sorted(
        [
            f"{STANDARD}.json",
            f"{STANDARD}_fitted.pkl",
            f"{STANDARD}_testdata.parquet",
            f"_run_index/{STANDARD}.json",
        ]
    )
    assert _files(results_dir, STANDARD) == set()
    assert STANDARD not in results_mod._results_cache
    assert STANDARD not in results_mod._outputs_index_cache
    assert STANDARD not in whatif_mod._fitted_wf_cache

    assert client.get(f"/api/results/{STANDARD}").status_code == 404
    assert client.get(f"/api/results/{STANDARD}/stats").status_code == 404
    assert set(_listed(client)) == {NESTED, KEPT}

    # The other runs are exactly as they were, on disk and in memory.
    assert {name: (results_dir / name).read_bytes() for name in _files(results_dir, KEPT)} == {
        **kept_before,
        f"_run_index/{KEPT}.json": (results_dir / "_run_index" / f"{KEPT}.json").read_bytes(),
    }
    assert KEPT in whatif_mod._fitted_wf_cache
    assert client.get(f"/api/results/{KEPT}").status_code == 200


def test_delete_removes_the_nested_fits_file(client, store):
    results_dir = store["results"]
    assert (results_dir / f"{NESTED}_nested.pkl").is_file()

    response = client.delete(f"/api/results/{NESTED}")

    assert response.status_code == 200, response.text
    assert f"{NESTED}_nested.pkl" in response.json()["removed"]
    assert _files(results_dir, NESTED) == set()
    assert _files(results_dir, STANDARD) and _files(results_dir, KEPT)


def test_deleting_twice_is_a_404_the_second_time(client):
    assert client.delete(f"/api/results/{STANDARD}").status_code == 200
    second = client.delete(f"/api/results/{STANDARD}")
    assert second.status_code == 404
    assert STANDARD in second.json()["detail"]


def test_unknown_job_is_a_404_and_removes_nothing(client, store):
    before = {p.name for p in store["results"].iterdir()}
    response = client.delete("/api/results/7a1b2c3d-0009-4e5f-8a9b-0c1d2e3f4a99")
    assert response.status_code == 404
    assert {p.name for p in store["results"].iterdir()} == before


def test_an_id_built_from_another_jobs_artefact_name_deletes_nothing(client, store):
    """``{job}_fitted`` names no run, so ``{job}_fitted.pkl`` must survive."""
    response = client.delete(f"/api/results/{STANDARD}_fitted")
    assert response.status_code == 404
    assert (store["results"] / f"{STANDARD}_fitted.pkl").is_file()


@pytest.mark.parametrize("bad_id", ["bad id!", "_jobs", "a..b", ".hidden"])
def test_an_unsafe_id_is_a_400(client, store, bad_id):
    before = {p.name for p in store["results"].iterdir()}
    response = client.delete(f"/api/results/{bad_id}")
    assert response.status_code == 400, response.text
    assert {p.name for p in store["results"].iterdir()} == before


def test_a_running_job_is_refused_then_deleted_once_it_has_finished(client, store):
    results_dir = store["results"]
    submitted = client.post("/api/workflow/run", json=_config([SLOW_FOREST], False, DENMARK_FILE))
    assert submitted.status_code == 200, submitted.text
    job_id = submitted.json()["job_id"]

    refused = client.delete(f"/api/results/{job_id}")
    status_then = client.get(f"/api/workflow/status/{job_id}").json()["status"]

    assert refused.status_code == 409, refused.text
    assert job_id in refused.json()["detail"]
    assert "Cancel it or wait" in refused.json()["detail"]
    # The refusal changed nothing: the job is still known and still going or done.
    assert status_then in ("pending", "running", "completed")

    deadline = time.time() + 240
    status = status_then
    while status in ("pending", "running") and time.time() < deadline:
        time.sleep(0.2)
        status = client.get(f"/api/workflow/status/{job_id}").json()["status"]
    assert status == "completed", client.get(f"/api/workflow/status/{job_id}").json()
    assert f"{job_id}.json" in _files(results_dir, job_id)
    assert f"{job_id}_fitted.pkl" in _files(results_dir, job_id)

    deleted = client.delete(f"/api/results/{job_id}")

    assert deleted.status_code == 200, deleted.text
    assert _files(results_dir, job_id) == set()
    # The job store forgets the run as well, in memory and in its file.
    assert client.get(f"/api/workflow/status/{job_id}").status_code == 404
    assert job_id not in (results_dir / "_jobs.json").read_text()
