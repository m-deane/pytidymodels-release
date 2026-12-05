"""Group labels come from the data, so the export HTML must escape them.

A nested run keyed by a group whose value is markup put that markup verbatim
into the header Export snapshot metrics table (also served by the /html report), where it
ran when the downloaded file was opened. The run is a real nested executor run;
nothing is mocked.
"""

from __future__ import annotations

import html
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

EVIL = '<img src=x onerror="alert(1)"></script><script>alert(2)</script>'
GROUPS = ("Norway", EVIL)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    results_dir = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(7)
    frames = []
    for group in GROUPS:
        x = rng.normal(0, 1, 80)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=80, freq="D"),
                    "country": group,
                    "x": x,
                    "y": 3.0 * x + rng.normal(0, 1, 80),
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


def _table(text: str) -> str:
    start = text.index("Model Performance")
    return text[start : text.index("</table>", start)]


def test_snapshot_table_escapes_a_markup_group_label(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot", json={"job_id": run[1], "include_charts": False}
    )
    assert response.status_code == 200, response.text
    table = _table(response.text)
    assert EVIL not in table
    assert f"<td>{html.escape(EVIL)}</td>" in table
    assert "<td>Norway</td>" in table


def test_snapshot_charts_keep_a_markup_group_label_inside_their_script(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot", json={"job_id": run[1], "include_charts": True}
    )
    assert response.status_code == 200, response.text
    # The label may appear in chart JSON, but it must not close the script element.
    assert "</script><script>alert(2)" not in response.text
