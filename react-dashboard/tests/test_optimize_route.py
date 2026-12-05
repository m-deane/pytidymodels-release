"""POST /api/optimize scores a stored fit and returns the best inputs."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip import linear_reg
from py_workflows import workflow


def _linear_fit():
    frame = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "y": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]}
    )
    return workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)


@pytest.fixture
def client():
    """Test client with API-key auth disabled, matching the What-If suite."""
    with patch("config.settings") as mock_cfg:
        mock_cfg.RESULTS_DIR = Path(tempfile.gettempdir()) / "test_results"
        mock_cfg.UPLOAD_DIR = Path(tempfile.gettempdir()) / "test_uploads"
        mock_cfg.WORKFLOWS_DIR = Path(tempfile.gettempdir()) / "test_workflows"
        mock_cfg.API_PREFIX = "/api"
        mock_cfg.API_TITLE = "test"
        mock_cfg.API_VERSION = "0.0.1"
        mock_cfg.DEBUG = False
        mock_cfg.CORS_ORIGINS = ["http://localhost:5173"]
        mock_cfg.REQUEST_TIMEOUT = 60
        mock_cfg.RATE_LIMIT_GENERAL = "1000/minute"
        mock_cfg.RATE_LIMIT_EXECUTE = "100/minute"
        mock_cfg.API_KEY = None
        mock_cfg.API_HOST = "127.0.0.1"

        with patch("api.routes.whatif.settings", mock_cfg):
            from main import app
            from fastapi.testclient import TestClient

            yield TestClient(app)


def test_optimize_returns_the_upper_bound_for_a_linear_fit(client):
    fit = _linear_fit()
    with patch("api.routes.optimize._load_fitted_workflows", return_value={"wf": fit}):
        response = client.post(
            "/api/optimize",
            json={
                "workflow_id": "job-1",
                "model_id": "wf",
                "baseline": {"x": 1.0},
                "decision_vars": {"x": {"low": 0, "high": 5}},
                "objective": "maximize",
                "seed": 1,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["method"] == "linprog"
    assert body["best_inputs"]["x"] == pytest.approx(5.0, abs=1e-2)
    assert body["predicted"] >= body["baseline_predicted"]


def test_optimize_rejects_an_outcome_decision_variable(client):
    fit = _linear_fit()
    with patch("api.routes.optimize._load_fitted_workflows", return_value={"wf": fit}):
        response = client.post(
            "/api/optimize",
            json={
                "workflow_id": "job-1",
                "model_id": "wf",
                "baseline": {"x": 1.0, "y": 2.0},
                "decision_vars": {"y": {"low": 0, "high": 5}},
                "objective": "maximize",
            },
        )
    assert response.status_code == 400
    assert "outcome" in response.json()["detail"].lower()


def _outcome_lag_fit():
    rows = 40
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=rows, freq="D"),
            "x": [float(i % 7) for i in range(rows)],
            "y": [float(i) + (i % 7) for i in range(rows)],
        }
    )
    from py_recipes import recipe

    rec = recipe(frame, "y ~ x").step_lag(["y"], lags=[1]).step_naomit()
    return workflow().add_recipe(rec).add_model(linear_reg()).fit(frame)


def test_optimize_refuses_a_recipe_built_on_outcome_lags_and_says_why(client):
    """One baseline row cannot supply the outcome history a lag recipe needs."""
    fit = _outcome_lag_fit()
    with patch("api.routes.optimize._load_fitted_workflows", return_value={"wf": fit}):
        response = client.post(
            "/api/optimize",
            json={
                "workflow_id": "job-1",
                "model_id": "wf",
                "baseline": {"x": 3.0},
                "decision_vars": {"x": {"low": 0, "high": 6}},
                "objective": "maximize",
                "seed": 1,
            },
        )
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "builds features from the outcome 'y'" in detail
    assert "predict() failed" not in detail
