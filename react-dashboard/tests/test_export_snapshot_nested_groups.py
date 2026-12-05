"""The header Export snapshot of a nested run shows every group's scores.

The snapshot pivoted ``stats`` by model id alone, so each later group's rows
(and each test row over its train row) overwrote the earlier ones: the table
and charts showed the last group's numbers as the model's, with no group
named. The run is a real nested executor run; nothing is mocked.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import export as export_route  # noqa: E402
from api.routes import results as results_route  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

GROUPS = {"Norway": 1.0, "Sweden": 25.0}


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    results_dir = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(5)
    frames = []
    for group, noise in GROUPS.items():
        x = rng.normal(0, 1, 80)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=80, freq="D"),
                    "country": group,
                    "x": x,
                    "y": 4.0 * x + rng.normal(0, noise, 80),
                }
            )
        )
    csv = results_dir / "panel.csv"
    pd.concat(frames).sort_values("date", kind="stable").to_csv(csv, index=False)
    config = {
        "column_roles": {"target": "y", "date": "date", "group": "country", "predictors": ["x"]},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "y ~ x", "steps": []}],
        "models": [{"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "nested", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    job_id = str(uuid.uuid4())
    execute_workflow_sync(str(csv), config, results_dir, job_id)
    return results_dir, job_id


@pytest.fixture
def client(run, monkeypatch):
    results_dir, _ = run
    monkeypatch.setattr(results_route.settings, "RESULTS_DIR", results_dir)
    app = FastAPI()
    app.include_router(export_route.router, prefix="/api/export")
    return TestClient(app)


def _rmse(run, group: str, split: str) -> float:
    results_dir, job_id = run
    stats = json.loads((results_dir / f"{job_id}.json").read_text())["stats"]
    (value,) = [
        s["value"]
        for s in stats
        if s.get("group") == group and s.get("split") == split and s.get("metric") == "rmse"
    ]
    return value


def _table(html: str) -> str:
    start = html.index("Model Performance")
    return html[start : html.index("</table>", start)]


def test_snapshot_table_has_each_groups_test_scores(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot", json={"job_id": run[1], "include_charts": True}
    )
    assert response.status_code == 200, response.text
    table = _table(response.text)
    assert "Model Performance (test rows)" in table
    assert "<th>Group</th>" in table
    for group in GROUPS:
        assert f"<td>{group}</td>" in table
        assert f"<td>{_rmse(run, group, 'test'):.4f}</td>" in table
        assert f"<td>{_rmse(run, group, 'train'):.4f}</td>" not in table
    # The charts label each bar with its group too.
    charts = response.text[response.text.index("<h2>Charts</h2>") :]
    assert "linear_reg · Norway" in charts and "linear_reg · Sweden" in charts


def test_group_filter_keeps_that_groups_metrics_only(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot",
        json={"job_id": run[1], "include_charts": False, "group": "Sweden"},
    )
    assert response.status_code == 200, response.text
    table = _table(response.text)
    assert f"<td>{_rmse(run, 'Sweden', 'test'):.4f}</td>" in table
    assert "Norway" not in table
