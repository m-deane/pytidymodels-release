"""A run on an upload with no sidecar still names its data file.

An unsaved upload (``POST /api/data/upload?save=false``) and an Example card's
copy write no ``.meta.json`` sidecar, so ``data_file_name`` came back null in
``GET /api/experiments/runs`` and the run label showed no file. The submitted
config now carries ``data_file_name``; the executor stores it in the result
metadata and the run history falls back to it when there is no sidecar. A
sidecar's name still wins, so a rename shows.
"""

from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.workflow as workflow_mod  # noqa: E402
from api.routes.workflow import WorkflowConfig  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti"]
UNSAVED = "7a1e2b3c-4d5e-4f60-8a1b-2c3d4e5f6a01"
SAVED = "7a1e2b3c-4d5e-4f60-8a1b-2c3d4e5f6a02"
RUN_UNSAVED = "8b2f3c4d-5e6f-4a71-9b2c-3d4e5f6a7b01"
RUN_SAVED = "8b2f3c4d-5e6f-4a71-9b2c-3d4e5f6a7b02"


def _payload(file_id: str, name: str) -> dict:
    return {
        "data_file_id": file_id,
        "data_file_name": name,
        "column_roles": {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(PREDICTORS), "steps": []}
        ],
        "models": [
            {"name": "Linear", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> dict:
    results_dir = tmp_path_factory.mktemp("named_results")
    uploads = tmp_path_factory.mktemp("named_uploads")
    raw = pd.read_csv(DATA)
    denmark = raw[raw["country"] == "Denmark"]
    for file_id in (UNSAVED, SAVED):
        denmark.to_csv(uploads / f"{file_id}.csv", index=False)
    (uploads / f"{SAVED}.meta.json").write_text(
        json.dumps({"file_id": SAVED, "name": "renamed", "original_filename": "renamed.csv"})
    )
    for job_id, file_id, name in (
        (RUN_UNSAVED, UNSAVED, "jodi_crude_5.csv"),
        (RUN_SAVED, SAVED, "denmark_upload.csv"),
    ):
        # The config the route hands the executor: the validated model, dumped.
        config = WorkflowConfig(**_payload(file_id, f"  {name}\n")).model_dump()
        executor = WorkflowExecutor(
            data_path=str(uploads / f"{file_id}.csv"), config=config, results_dir=results_dir
        )
        executor.save_results(executor.execute(), job_id)
    return {"results": results_dir, "uploads": uploads}


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", store["results"])
    monkeypatch.setattr(settings, "UPLOAD_DIR", store["uploads"])
    monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()


def test_the_result_metadata_records_the_submitted_name(store):
    saved = json.loads((store["results"] / f"{RUN_UNSAVED}.json").read_text())
    assert saved["metadata"]["data_file_name"] == "jodi_crude_5.csv"


def test_listing_names_an_upload_with_no_sidecar(client):
    response = client.get("/api/experiments/runs")
    assert response.status_code == 200, response.text
    runs = {run["job_id"]: run for run in response.json()["runs"]}
    assert runs[RUN_UNSAVED]["data_file_id"] == UNSAVED
    assert runs[RUN_UNSAVED]["data_file_name"] == "jodi_crude_5.csv"
    # A sidecar's (renamed) name wins over the recorded one.
    assert runs[RUN_SAVED]["data_file_name"] == "renamed.csv"


def test_single_run_and_config_routes_name_it_too(client):
    one = client.get(f"/api/experiments/runs/{RUN_UNSAVED}")
    assert one.status_code == 200, one.text
    assert one.json()["data_file_name"] == "jodi_crude_5.csv"
    config = client.get(f"/api/experiments/runs/{RUN_UNSAVED}/config")
    assert config.status_code == 200, config.text
    assert config.json()["data_file_name"] == "jodi_crude_5.csv"


def test_an_overlong_name_is_refused():
    with pytest.raises(ValueError):
        WorkflowConfig(**_payload(UNSAVED, "x" * 300))
