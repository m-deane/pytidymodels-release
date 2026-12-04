"""
Tests for the AutoML API endpoints.

Tests cover:
- GET /api/automl/presets - listing available presets
- POST /api/automl/build - running auto_ml with mocked execution
- Input validation (invalid preset, missing outcome column, no data)
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Add backend to path so imports work
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data():
    """Create a simple numeric DataFrame for testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "x1": np.random.randn(n),
        "x2": np.random.rand(n) * 10,
        "y": np.random.randn(n),
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
    })


@pytest.fixture
def client():
    """Create a FastAPI test client."""
    from fastapi.testclient import TestClient
    from main import app
    return TestClient(app)


# ---------------------------------------------------------------------------
# GET /api/automl/presets
# ---------------------------------------------------------------------------


class TestPresetsEndpoint:
    """Tests for the presets listing endpoint."""

    def test_get_presets_returns_list(self, client):
        """Presets endpoint should return a list of available presets."""
        response = client.get("/api/automl/presets")
        assert response.status_code == 200
        data = response.json()
        assert "presets" in data
        assert isinstance(data["presets"], list)
        assert len(data["presets"]) >= 3

    def test_preset_has_required_fields(self, client):
        """Each preset should have name, description, estimated_time, n_models, icon."""
        response = client.get("/api/automl/presets")
        data = response.json()
        for preset in data["presets"]:
            assert "name" in preset
            assert "description" in preset
            assert "estimated_time" in preset
            assert "n_models" in preset
            assert "icon" in preset
            assert isinstance(preset["n_models"], int)
            assert preset["n_models"] > 0

    def test_preset_names_are_valid(self, client):
        """All preset names should be from the known set."""
        response = client.get("/api/automl/presets")
        data = response.json()
        valid_names = {"quick", "interpretable", "full", "time_series", "boosting"}
        for preset in data["presets"]:
            assert preset["name"] in valid_names


# ---------------------------------------------------------------------------
# POST /api/automl/build - Validation
# ---------------------------------------------------------------------------


class TestBuildValidation:
    """Tests for request validation on the build endpoint."""

    def test_invalid_preset_returns_400(self, client):
        """Using an invalid preset name should return 400."""
        response = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "invalid_preset",
            "outcome": "y",
        })
        assert response.status_code == 400
        assert "Invalid preset" in response.json()["detail"]

    def test_missing_outcome_returns_422(self, client):
        """Outcome is required and missing it should return 422 (validation error)."""
        response = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "quick",
        })
        assert response.status_code == 422

    @patch("api.routes.automl._load_uploaded_data")
    def test_outcome_not_in_data_returns_400(self, mock_load, client, sample_data):
        """Outcome column not found in data should return 400."""
        mock_load.return_value = sample_data
        response = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "quick",
            "outcome": "nonexistent_column",
        })
        assert response.status_code == 400
        assert "not found" in response.json()["detail"]


# ---------------------------------------------------------------------------
# POST /api/automl/build - Successful Execution
# ---------------------------------------------------------------------------


class TestBuildExecution:
    """Tests for successful auto_ml execution."""

    @patch("api.routes.automl._load_uploaded_data")
    @patch("api.routes.automl._run_automl")
    def test_build_returns_leaderboard(self, mock_run, mock_load, client, sample_data):
        """Successful build should return job_id, preset, n_workflows, and leaderboard."""
        mock_load.return_value = sample_data
        mock_run.return_value = {
            "n_workflows": 3,
            "file_id": "dataset-1",
            "preset": "quick",
            "leaderboard": [
                {"wflow_id": "linear_reg", "metric": "rmse", "value": 0.95, "rank": 1},
                {"wflow_id": "rand_forest", "metric": "rmse", "value": 1.02, "rank": 2},
                {"wflow_id": "xgboost", "metric": "rmse", "value": 1.10, "rank": 3},
            ],
            "data_info": {
                "n_rows": 100,
                "n_cols": 3,
                "n_numeric": 2,
                "n_categorical": 0,
                "n_datetime": 1,
                "has_datetime": True,
                "detected_date_column": "date",
                "is_small": True,
                "is_high_dim": False,
                "suggested_preset": "quick",
            },
        }

        response = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "quick",
            "outcome": "y",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "complete"
        assert data["preset"] == "quick"
        assert data["n_workflows"] == 3
        assert len(data["leaderboard"]) == 3
        assert "job_id" in data
        assert data["leaderboard"][0]["wflow_id"] == "linear_reg"

    @patch("api.routes.automl._load_uploaded_data")
    @patch("api.routes.automl._run_automl")
    def test_build_with_date_column(self, mock_run, mock_load, client, sample_data):
        """Build with explicit date_column should pass it through."""
        mock_load.return_value = sample_data
        mock_run.return_value = {
            "n_workflows": 7,
            "file_id": "dataset-1",
            "preset": "time_series",
            "leaderboard": [{"wflow_id": "arima", "metric": "rmse", "value": 0.80}],
            "data_info": {"n_rows": 100, "n_cols": 3, "has_datetime": True},
        }

        response = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "time_series",
            "outcome": "y",
            "date_column": "date",
        })
        assert response.status_code == 200

        # Verify date_column was passed to _run_automl
        call_args = mock_run.call_args
        assert call_args[0][3] == "date"  # positional arg: date_column

    @patch("api.routes.automl._load_uploaded_data")
    @patch("api.routes.automl._run_automl")
    def test_build_saves_results(self, mock_run, mock_load, client, sample_data, tmp_path):
        """Build should save results JSON to RESULTS_DIR."""
        mock_load.return_value = sample_data
        mock_run.return_value = {
            "n_workflows": 3,
            "file_id": "dataset-1",
            "preset": "quick",
            "leaderboard": [{"wflow_id": "linear_reg", "metric": "rmse", "value": 0.95}],
            "data_info": {"n_rows": 100, "n_cols": 3},
        }

        with patch("api.routes.automl.settings") as mock_settings:
            mock_settings.RESULTS_DIR = tmp_path
            mock_settings.UPLOAD_DIR = tmp_path
            mock_settings.RATE_LIMIT_EXECUTE = "100/minute"

            response = client.post("/api/automl/build", json={
                "file_id": "dataset-1",
                "preset": "quick",
                "outcome": "y",
            })
            assert response.status_code == 200
            job_id = response.json()["job_id"]

            # Check result file was written
            result_file = tmp_path / f"{job_id}.json"
            assert result_file.exists()


# ---------------------------------------------------------------------------
# GET /api/automl/status/{job_id}
# ---------------------------------------------------------------------------


class TestStatusEndpoint:
    """Tests for the job status endpoint."""

    def test_unknown_job_returns_404(self, client):
        """Unknown job ID should return 404."""
        response = client.get("/api/automl/status/nonexistent-job-id")
        assert response.status_code == 404

    @patch("api.routes.automl._load_uploaded_data")
    @patch("api.routes.automl._run_automl")
    def test_completed_job_returns_status(self, mock_run, mock_load, client, sample_data):
        """After build, status endpoint should return the job details."""
        mock_load.return_value = sample_data
        mock_run.return_value = {
            "n_workflows": 3,
            "file_id": "dataset-1",
            "preset": "quick",
            "leaderboard": [{"wflow_id": "lr", "metric": "rmse", "value": 1.0}],
            "data_info": {"n_rows": 100},
        }

        build_resp = client.post("/api/automl/build", json={
            "file_id": "dataset-1",
            "preset": "quick",
            "outcome": "y",
        })
        job_id = build_resp.json()["job_id"]

        status_resp = client.get(f"/api/automl/status/{job_id}")
        assert status_resp.status_code == 200
        data = status_resp.json()
        assert data["status"] == "complete"
        assert data["preset"] == "quick"
