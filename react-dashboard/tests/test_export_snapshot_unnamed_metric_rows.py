"""HTML report export on an ordinary multi-model run.

A standard run's ``stats`` holds one wide summary row per model
(``test_rmse``, ``test_mae``, ...) whose ``metric`` is null, beside the long
``metric``/``value`` rows. The report builders used that null as a column
name and then sorted the names, so every such run answered 500 with
"'<' not supported between instances of 'NoneType' and 'str'".

The run is produced by ``execute_workflow_sync`` (what ``/api/workflow/run``
calls) on ``_md/__data/preem.csv``; nothing is mocked.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import export as export_route  # noqa: E402
from api.routes import results as results_route  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

DATA = REPO / "_md" / "__data" / "preem.csv"
PREDICTORS = ["mean_nwe_lsfo_crack_trade_month", "new_sweet_sr_margin"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """A two-model standard run stored in its own results directory."""
    results_dir = tmp_path_factory.mktemp("results")
    job_id = str(uuid.uuid4())
    csv = results_dir / "train.csv"
    pd.read_csv(DATA, encoding="utf-8-sig").to_csv(csv, index=False)
    config = {
        "column_roles": {"target": "target", "date": "date", "predictors": PREDICTORS},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "target ~ " + " + ".join(PREDICTORS), "steps": []}],
        "models": [
            {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
            {"name": "tree", "model_type": "decision_tree", "engine": "sklearn", "params": {}},
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "time_series_cv", "enabled": False, "initial": 30, "assess": 6},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    execute_workflow_sync(str(csv), config, results_dir, job_id)
    return results_dir, job_id


@pytest.fixture
def client(run, monkeypatch):
    results_dir, _ = run
    monkeypatch.setattr(results_route.settings, "RESULTS_DIR", results_dir)
    app = FastAPI()
    app.include_router(export_route.router, prefix="/api/export")
    return TestClient(app)


def test_run_has_a_summary_row_without_a_metric_name(run):
    """The condition the export must survive is present in a real run."""
    results_dir, job_id = run
    stored = json.loads((results_dir / f"{job_id}.json").read_text())
    unnamed = [row for row in stored["stats"] if row.get("metric") is None]
    assert unnamed, "expected a wide summary row with a null metric"
    assert any(row.get("test_rmse") is not None for row in unnamed)


def test_dashboard_snapshot_builds_for_a_standard_run(run, client):
    _, job_id = run
    response = client.post(
        "/api/export/dashboard-snapshot",
        json={"job_id": job_id, "include_charts": True, "include_data": True},
    )
    assert response.status_code == 200, response.text
    html = response.text
    assert "Model Performance" in html
    assert "<th>RMSE</th>" in html
    assert "<th>NONE</th>" not in html
    # Both charts that read the metric rows are drawn, not silently skipped.
    assert "Metrics Heatmap" in html
    assert "Metrics Summary Table" in html


def test_html_report_builds_for_a_standard_run(run, client):
    _, job_id = run
    response = client.post("/api/export/html", json={"workflow_id": job_id})
    assert response.status_code == 200, response.text
