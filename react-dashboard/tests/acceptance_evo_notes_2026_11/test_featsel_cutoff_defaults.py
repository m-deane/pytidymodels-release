"""F2 review: the cutoff filters fail on every default run.

``step_filter_anova``, ``step_filter_rf_importance``, ``step_filter_mutual_info``,
``step_filter_roc_auc``, ``step_filter_chisq`` and ``step_select_lofo`` raise
"Must specify one of: threshold, top_n, or top_p" and ``step_select_screening``
raises "Must specify either refined_top_n or refined_threshold" when the page
sends no parameter overrides, which is what ticking the method does. Each runs
with a cutoff set (for example ``top_p=0.5``).

A default run must finish with status ``ok``, and the recipe snippet the page
exports must name the cutoff that was applied so the result is reproducible.

Real repo data: ``react-dashboard/backend/sample_data/preem.csv``.
"""

from __future__ import annotations

import re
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

CUTOFF_STEPS = (
    "step_filter_anova",
    "step_filter_rf_importance",
    "step_filter_mutual_info",
    "step_filter_roc_auc",
    "step_filter_chisq",
    "step_select_lofo",
    "step_select_screening",
)

CUTOFF_IN_CODE = re.compile(r"\b(threshold|top_n|top_p|refined_top_n|refined_threshold)=")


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


def test_cutoff_filters_run_with_default_parameters(client):
    loaded = client.post("/api/data/sample-datasets/preem/load")
    assert loaded.status_code == 200, loaded.text
    body = {
        "file_id": loaded.json()["file_id"],
        "outcome": "target",
        "date_column": "date",
        "methods": [{"step": s, "params": {}} for s in CUTOFF_STEPS],
    }
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    by_step = {r["step"]: r for r in response.json()["results"]}

    offenders = []
    for step in CUTOFF_STEPS:
        result = by_step[step]
        if result["status"] != "ok":
            offenders.append((step, result["status"], (result.get("error") or "")[:80]))
        elif not CUTOFF_IN_CODE.search(result["code"]):
            offenders.append((step, "code omits the applied cutoff", result["code"]))
        elif not result["kept"]:
            offenders.append((step, "default cutoff kept no column", result["code"]))
    assert offenders == [], offenders
