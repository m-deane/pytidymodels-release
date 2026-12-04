"""F6: fold stability on the Feature Selection page.

Before: each method ran once on the whole frame, so the page could not say
whether a kept column is kept consistently or only on this sample.

After: with ``stability_folds=k`` the run also re-runs each method on k
resample folds and returns a ``stability`` table, one row per (ok method,
candidate column): ``step``, ``column``, ``n_folds``, ``n_selected`` (folds
that kept the column) and ``frequency`` (``n_selected / n_folds``).

Real repo data: ``react-dashboard/backend/sample_data/preem.csv``.
"""

from __future__ import annotations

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

FOLDS = 3
METHODS = ("step_select_corr", "step_vif")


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


def test_run_reports_per_fold_selection_frequency(client):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "target",
        "date_column": "date",
        "stability_folds": FOLDS,
        "methods": [{"step": s, "params": {}} for s in METHODS],
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    report = response.json()
    assert "stability" in report, sorted(report)

    ok_steps = {r["step"] for r in report["results"] if r["status"] == "ok"}
    assert ok_steps == set(METHODS)
    rows = report["stability"]
    pairs = {(row["step"], row["column"]) for row in rows}
    assert pairs == {(s, c) for s in ok_steps for c in report["candidate_columns"]}
    for row in rows:
        assert row["n_folds"] == FOLDS
        assert 0 <= row["n_selected"] <= FOLDS
        assert row["frequency"] == pytest.approx(row["n_selected"] / FOLDS)
