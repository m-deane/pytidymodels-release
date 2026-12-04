"""F4: the Feature Selection run executes its methods in parallel.

Before: ``run_feature_selection`` ran the selected methods one after another,
so the wall time of a run was the sum of the per-method times.

After: with ``n_jobs`` workers the methods overlap. Each method still runs in
its own process, and its ``elapsed_seconds`` is its own wall time, so the run's
wall time must be clearly below the sum of the method times.

Real repo data: ``react-dashboard/backend/sample_data/preem.csv``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402

METHODS = (
    "step_select_block_permutation",
    "step_select_fold_aware_importance",
    "step_select_consensus_boruta",
    "step_select_stepwise",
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


def test_methods_overlap_in_time(client):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "target",
        "date_column": "date",
        "n_jobs": len(METHODS),
        "methods": [{"step": s, "params": {}} for s in METHODS],
    }
    started = time.monotonic()
    response = client.post("/api/feature-selection/run", json=body)
    wall = time.monotonic() - started
    assert response.status_code == 200, response.text
    results = response.json()["results"]

    assert [r["step"] for r in results] == list(METHODS)
    assert [r["status"] for r in results] == ["ok"] * len(METHODS)
    total = sum(r["elapsed_seconds"] for r in results)
    assert wall < 0.75 * total, "wall {0:.1f}s vs summed method time {1:.1f}s".format(wall, total)
