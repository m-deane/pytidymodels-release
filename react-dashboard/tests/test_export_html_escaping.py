"""Every HTML export escapes the run data and request text it writes.

The header Export snapshot (/dashboard-snapshot), the HTML report (/html) and the
single-chart HTML export (/chart) put request text (the title), run labels (group
values), coefficient terms (a category level reaches the term name) and output
cells into HTML. Each of those is markup here, from a real executor run with a
real PyMC fit (it is the engine whose coefficients carry ``term``/``estimate``,
the columns the snapshot's Top Features table reads). Nothing is mocked.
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
# Raw fragments that must never survive into an exported page.
RAW_MARKUP = ("<img src=x", "<script>alert(2)", "</script><script>")
CHART_TYPES = (
    "forecast",
    "residuals",
    "comparison",
    "metrics_summary",
    "feature_importance",
    "coefficients_table",
    "metrics_table",
)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    pytest.importorskip("pymc")
    results_dir = tmp_path_factory.mktemp("results")
    rng = np.random.default_rng(7)
    frames = []
    for group in ("Norway", EVIL):
        x = rng.normal(0, 1, 80)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=80, freq="D"),
                    "country": group,
                    # "0plain" sorts before "<", so the markup level is the
                    # non-reference level and names a coefficient term.
                    "kind": np.where(np.arange(80) % 2 == 0, "0plain", EVIL),
                    "x": x,
                    "y": 3.0 * x + rng.normal(0, 1, 80),
                }
            )
        )
    csv = results_dir / "panel.csv"
    pd.concat(frames).sort_values("date", kind="stable").to_csv(csv, index=False)
    config = {
        "column_roles": {
            "target": "y",
            "date": "date",
            "group": "country",
            "predictors": ["x", "kind"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "f", "formula": "y ~ x + kind", "steps": []}],
        "models": [
            {
                "name": "bayes",
                "model_type": "linear_reg",
                "engine": "pymc",
                "params": {"draws": 200, "tune": 200, "chains": 1},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "global", "per_group_prep": True},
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


def _assert_no_raw_markup(text: str) -> None:
    for fragment in RAW_MARKUP:
        assert fragment not in text, f"raw markup {fragment!r} survived the export"


def test_the_run_carries_the_markup_into_terms_and_groups(run, client):
    # Guards the premise: the labels the exports must escape are in the run.
    import json

    results_dir, job_id = run
    stored = json.loads((results_dir / f"{job_id}.json").read_text())
    assert not stored["workflow_errors"], stored["workflow_errors"]
    assert f"kind[T.{EVIL}]" in {row.get("term") for row in stored["coefficients"]}
    assert EVIL in {row.get("group") for row in stored["outputs"]}


def test_snapshot_escapes_title_terms_and_data_cells(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot",
        json={
            "job_id": run[1],
            "title": EVIL,
            "include_charts": True,
            "include_data": True,
        },
    )
    assert response.status_code == 200, response.text
    text = response.text
    _assert_no_raw_markup(text)
    escaped = html.escape(EVIL)
    assert f"<title>{escaped}</title>" in text
    assert f"<h1>{escaped}</h1>" in text
    # Top Features: the coefficient term built from the markup level.
    assert f"<td>{html.escape(f'kind[T.{EVIL}]')}</td>" in text
    # Data table: the group cell of the markup series.
    data = text[text.index("<h2>Data (first") :]
    assert f"<td>{escaped}</td>" in data


def test_snapshot_of_the_markup_group_escapes_it(run, client):
    response = client.post(
        "/api/export/dashboard-snapshot",
        json={"job_id": run[1], "group": EVIL, "include_charts": True, "include_data": True},
    )
    assert response.status_code == 200, response.text
    _assert_no_raw_markup(response.text)
    assert f"<td>{html.escape(EVIL)}</td>" in response.text


def test_html_report_escapes_title_terms_and_data_cells(run, client):
    response = client.post(
        "/api/export/html",
        json={"workflow_id": run[1], "title": EVIL, "include_sections": ["predictions"]},
    )
    assert response.status_code == 200, response.text
    text = response.text
    _assert_no_raw_markup(text)
    escaped = html.escape(EVIL)
    assert f"<h1>{escaped}</h1>" in text
    assert f"<td>{html.escape(f'kind[T.{EVIL}]')}</td>" in text
    assert f"<td>{escaped}</td>" in text[text.index("<h2>Data (first") :]


@pytest.mark.parametrize("chart_type", CHART_TYPES)
def test_chart_html_export_keeps_labels_inside_the_chart_json(run, client, chart_type):
    response = client.post(
        "/api/export/chart",
        json={"job_id": run[1], "chart_type": chart_type, "format": "html"},
    )
    assert response.status_code == 200, response.text
    _assert_no_raw_markup(response.text)
