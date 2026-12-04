"""The Experiments run history lists run results, not every JSON file in the folder.

``RESULTS_DIR`` also collects files that are not runs: the report exporter's
``report_<id>.pdf.json``, caches, and whatever object was posted to
``POST /api/results/import``. The folder here holds one real run saved by the
executor, a result imported through ``POST /api/results/import-bundle``, and
three files of those other kinds.
"""

from __future__ import annotations

import json
import os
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
from config import settings  # noqa: E402
from services import run_history  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti"]

RUN = "3b7e9a1c-5d2f-4c8e-9a0b-6c5d4e3f2a01"
BUNDLE = "bundle-1700000000000"
REPORT = "report_3b7e9a1c.pdf"
CACHE = "3b7e9a1c_shapcache"
ARBITRARY = "arbitrary-import"

CONFIG = {
    "column_roles": {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS},
    "split_config": {"type": "initial_time_split", "prop": 0.8},
    "recipes": [
        {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(PREDICTORS), "steps": []}
    ],
    "models": [
        {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
    ],
    "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
    "tuning": {"method": "none"},
    "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
    "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
    "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
}


@pytest.fixture(scope="module")
def run_file(tmp_path_factory) -> Path:
    """One real run on Denmark's rows of the refinery data, saved by the executor."""
    folder = tmp_path_factory.mktemp("only_runs_source")
    data_path = folder / "denmark.csv"
    raw = pd.read_csv(DATA)
    raw[raw["country"] == "Denmark"].to_csv(data_path, index=False)
    executor = WorkflowExecutor(data_path=str(data_path), config=CONFIG, results_dir=folder)
    return Path(executor.save_results(executor.execute(), RUN))


@pytest.fixture
def client(run_file, tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
    results_mod._results_cache.clear()
    from main import app

    api = TestClient(app)
    (results_dir / f"{RUN}.json").write_bytes(run_file.read_bytes())
    run = json.loads(run_file.read_text())
    imported = api.post(
        "/api/results/import-bundle",
        json={
            "job_id": BUNDLE,
            "outputs": run["outputs"][:20],
            "coefficients": run["coefficients"],
            "stats": run["stats"],
        },
    )
    assert imported.status_code == 200, imported.text
    (results_dir / f"{REPORT}.json").write_text(json.dumps({"title": "Q3 report", "tiles": []}))
    (results_dir / f"{CACHE}.json").write_text(json.dumps({"a": 1}))
    arbitrary = api.post(
        "/api/results/import", json={"job_id": ARBITRARY, "result_json": {"note": "no results"}}
    )
    assert arbitrary.status_code == 200, arbitrary.text

    base = 1_700_000_000
    for position, name in enumerate([RUN, BUNDLE, REPORT, CACHE, ARBITRARY]):
        os.utime(results_dir / f"{name}.json", (base + position * 60, base + position * 60))
    yield api
    results_mod._results_cache.clear()


def _listing(client) -> dict:
    response = client.get("/api/experiments/runs", params={"limit": 100})
    assert response.status_code == 200, response.text
    return response.json()


def test_only_run_results_are_listed_and_the_rest_are_counted_as_skipped(client):
    body = _listing(client)
    assert [run["job_id"] for run in body["runs"]] == [BUNDLE, RUN]
    assert body["total"] == 5
    assert body["skipped"] == 3
    run = {r["job_id"]: r for r in body["runs"]}[RUN]
    assert run["n_models"] == 1 and run["models"] == ["linear_reg"]
    assert run["primary_value"] is not None


def test_a_file_that_is_not_a_run_is_parsed_once(client):
    path = settings.RESULTS_DIR / f"{REPORT}.json"
    parsed = []

    def load(result_path: Path):
        parsed.append(result_path.name)
        return json.loads(result_path.read_text())

    for _ in range(3):
        assert run_history.run_summary(REPORT, path, settings.RESULTS_DIR, load=load) is None
    assert parsed == [path.name]

    # Replaced by a run under the same name: summarised again, and listed.
    path.write_bytes((settings.RESULTS_DIR / f"{RUN}.json").read_bytes())
    summary = run_history.run_summary(REPORT, path, settings.RESULTS_DIR, load=load)
    assert summary is not None and summary["n_models"] == 1
    assert parsed == [path.name, path.name]


def test_a_summary_stored_before_non_runs_were_recognised_is_rebuilt(client):
    """An index entry written by the earlier listing (which summarised any object as a
    completed run with no models) must not keep a non-run on the list."""
    path = settings.RESULTS_DIR / f"{CACHE}.json"
    stat = path.stat()
    index = run_history.index_dir(settings.RESULTS_DIR)
    index.mkdir(exist_ok=True)
    (index / f"{CACHE}.json").write_text(
        json.dumps(
            {
                "version": 1,
                "result_size": stat.st_size,
                "result_mtime_ns": stat.st_mtime_ns,
                "summary": {
                    "status": "completed",
                    "data_file": None,
                    "models": [],
                    "n_models": 0,
                    "primary_metric": "rmse",
                    "primary_metric_source": "default",
                    "primary_value": None,
                    "primary_split": None,
                    "primary_scope": None,
                    "best_model": None,
                    "fit_mode": None,
                    "tuning_method": None,
                },
            }
        )
    )
    assert CACHE not in {run["job_id"] for run in _listing(client)["runs"]}


@pytest.mark.parametrize(
    "payload, expected",
    [
        ({"outputs": [], "stats": []}, True),
        ({"outputs": [{"date": "2024-01-01"}], "stats": [{"metric": "rmse"}], "x": 1}, True),
        ({"outputs": [], "coefficients": []}, False),
        ({"stats": []}, False),
        ({"outputs": {}, "stats": []}, False),
        ({"title": "report"}, False),
        (["outputs", "stats"], False),
    ],
)
def test_is_run_result(payload, expected):
    assert run_history.is_run_result(payload) is expected
