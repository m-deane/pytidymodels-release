"""F2 review: ``GET /api/feature-selection/steps`` must not offer a step as
runnable when a run with the page's inputs can never succeed.

Two groups were reported ``runnable: true`` and then failed on every run of the
real ``preem`` sample dataset:

* steps whose optional dependency is not installed (``feature_engine``,
  ``pyHSICLasso``, ``powershap``, ``probatus``, ``shap``, ``knockpy``, ``asgl``);
* steps that need a Python object the JSON parameter editor cannot express
  (a fitted/unfitted estimator, another step, a CV splitter, a list of steps).

The invariant per step: either the catalogue says ``runnable: false`` with a
reason, or a run with default parameters finishes with status ``ok`` and keeps
at least one candidate column.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402

#: step -> import name of the optional package it needs.
OPTIONAL_DEPENDENCY = {
    "step_select_psi": "feature_engine",
    "step_select_smart_corr": "feature_engine",
    "step_select_hsic_lasso": "pyHSICLasso",
    "step_select_powershap": "powershap",
    "step_select_shaprfecv": "probatus",
    "step_select_purged_background_shap": "shap",
    "step_select_knockoff": "knockpy",
    "step_select_sgl": "asgl",
}

#: steps whose required input is a Python object (estimator, step, splitter).
OBJECT_ARGUMENT_STEPS = (
    "step_select_shap",
    "step_select_permutation",
    "step_select_sage",
    "step_select_ts_stability",
    "step_select_ts_cv",
    "step_select_genetic_algorithm",
    "step_select_genetic_rl",
    "step_safe",
    "step_safe_v2",
    "step_eix",
    "step_select_two_stage",
    "step_select_grouped",
    "step_select_aggregator",
)


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache.clear()
    app = FastAPI()
    app.include_router(data_routes.router, prefix="/api/data")
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.clear()


def _catalogue(client) -> dict:
    response = client.get("/api/feature-selection/steps")
    assert response.status_code == 200, response.text
    return {row["step"]: row for row in response.json()}


def _default_run(client, steps):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "target",
        "date_column": "date",
        "methods": [{"step": s, "params": {}} for s in steps],
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    return {r["step"]: r for r in response.json()["results"]}


def test_missing_optional_dependency_is_not_runnable(client):
    catalogue = _catalogue(client)
    offenders = []
    for step, module in OPTIONAL_DEPENDENCY.items():
        if importlib.util.find_spec(module) is not None:
            continue
        row = catalogue[step]
        reason = (row.get("not_runnable_reason") or "").lower()
        if row["runnable"] or module.lower() not in reason:
            offenders.append((step, module, row["runnable"], row.get("not_runnable_reason")))
    assert offenders == [], offenders


def test_object_argument_steps_are_not_offered_unless_a_default_run_works(client):
    catalogue = _catalogue(client)
    offered = [s for s in OBJECT_ARGUMENT_STEPS if catalogue[s]["runnable"]]
    results = _default_run(client, offered) if offered else {}
    offenders = []
    for step in offered:
        result = results[step]
        if result["status"] != "ok" or not result["kept"]:
            offenders.append((step, result["status"], (result.get("error") or "")[:90]))
    assert offenders == [], offenders
