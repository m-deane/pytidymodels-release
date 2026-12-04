"""
Tests for model save/load route functions.

Tests cover:
- save_model() - saves model results with metadata
- list_saved_models() - lists saved models
- load_model() - loads saved results
- delete_saved_model() - removes saved model
- Path traversal protection
"""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def run(coro):
    """Run an async coroutine synchronously.

    ``asyncio.get_event_loop()`` raises on Python 3.12 once pytest-asyncio has
    closed the main-thread loop. ``asyncio.run`` owns a fresh loop.
    """
    return asyncio.run(coro)


def create_saved_model(saved_models_dir: Path, model_id: str, name: str, results: dict) -> Path:
    """Manually create a saved model directory for load/delete tests."""
    model_dir = saved_models_dir / model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    with open(model_dir / "results.json", "w") as f:
        json.dump(results, f)

    metadata = {
        "id": model_id,
        "name": name,
        "model_type": "linear_reg",
        "engine": "sklearn",
        "formula": "y ~ lag_1",
        "training_date": "2024-01-15T10:30:00",
        "metrics": {"test_rmse": 0.452, "test_rsq": 0.873},
        "config": {"cv_folds": 5},
        "job_id": "job-test-001",
        "model_id": None,
    }
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)

    return model_dir


@pytest.fixture
def sample_results_file(tmp_path):
    """Write a sample results JSON to simulate a completed workflow run."""
    results_data = {
        "outputs": [
            {
                "date": "2024-01-01",
                "actuals": 10.0,
                "fitted": 9.5,
                "model_id": "m1",
                "split": "train",
            },
            {
                "date": "2024-01-02",
                "actuals": 12.0,
                "fitted": 11.8,
                "model_id": "m1",
                "split": "test",
            },
        ],
        "coefficients": [
            {"variable": "lag_1", "coefficient": 0.85, "model_id": "m1"},
        ],
        "stats": [
            {
                "model_id": "m1",
                "wflow_id": "recipe_1_linear_reg",
                "model": "linear_reg",
                "engine": "sklearn",
                "formula": "y ~ lag_1",
                "test_rmse": 0.452,
                "test_rsq": 0.873,
                "test_mae": 0.321,
            }
        ],
    }
    job_id = "job-test-001"
    result_path = tmp_path / f"{job_id}.json"
    with open(result_path, "w") as f:
        json.dump(results_data, f)
    return job_id, results_data, tmp_path


# ---------------------------------------------------------------------------
# POST /api/models/save
# ---------------------------------------------------------------------------


class TestModelSave:
    """Tests for the save_model() route function."""

    def _run_save(
        self,
        name: str,
        job_id: str,
        results_tmp: Path,
        saved_models_dir: Path,
        metrics=None,
        config=None,
        model_id=None,
    ):
        """Helper to run save_model with patched directories."""
        import api.routes.models as models_module
        from api.routes.models import save_model, SaveModelRequest

        request = SaveModelRequest(
            name=name,
            job_id=job_id,
            metrics=metrics,
            config=config,
            model_id=model_id,
        )

        original_results_dir = models_module.settings.RESULTS_DIR
        models_module.settings.__dict__["RESULTS_DIR"] = results_tmp

        try:
            with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
                return run(save_model(request))
        finally:
            models_module.settings.__dict__["RESULTS_DIR"] = original_results_dir

    def test_save_returns_ok_status(self, sample_results_file, tmp_path):
        """save_model() returns status=ok with an id."""
        job_id, _, results_tmp = sample_results_file
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        result = self._run_save("My Model", job_id, results_tmp, saved_models_dir)

        assert result["status"] == "ok"
        assert result["name"] == "My Model"
        assert "id" in result
        assert "file_size_bytes" in result

    def test_save_creates_directory_with_results_and_metadata(self, sample_results_file, tmp_path):
        """save_model() creates a directory containing results.json and metadata.json."""
        job_id, _, results_tmp = sample_results_file
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        result = self._run_save("Sales Model", job_id, results_tmp, saved_models_dir)

        model_id = result["id"]
        model_dir = saved_models_dir / model_id

        assert (model_dir / "results.json").exists()
        assert (model_dir / "metadata.json").exists()

    def test_save_writes_correct_metadata(self, sample_results_file, tmp_path):
        """Saved metadata.json has the correct name and metrics."""
        job_id, _, results_tmp = sample_results_file
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        result = self._run_save(
            "Metrics Model",
            job_id,
            results_tmp,
            saved_models_dir,
            metrics={"rmse": 0.45, "rsq": 0.88},
        )

        model_id = result["id"]
        with open(saved_models_dir / model_id / "metadata.json") as f:
            meta = json.load(f)

        assert meta["name"] == "Metrics Model"
        assert meta["metrics"] == {"rmse": 0.45, "rsq": 0.88}

    def test_save_raises_404_for_missing_job(self, tmp_path):
        """save_model() raises HTTPException 404 when job results don't exist."""
        from fastapi import HTTPException
        from api.routes.models import save_model, SaveModelRequest

        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            request = SaveModelRequest(name="Nonexistent", job_id="does-not-exist")
            with pytest.raises(HTTPException) as exc_info:
                run(save_model(request))

        assert exc_info.value.status_code == 404
        assert "not found" in exc_info.value.detail.lower()

    def test_save_extracts_model_info_from_results(self, sample_results_file, tmp_path):
        """save_model() extracts model_type, engine, formula from results stats."""
        job_id, _, results_tmp = sample_results_file
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        result = self._run_save("Auto Extract", job_id, results_tmp, saved_models_dir)

        with open(saved_models_dir / result["id"] / "metadata.json") as f:
            meta = json.load(f)

        assert meta["model_type"] == "linear_reg"
        assert meta["engine"] == "sklearn"
        assert meta["formula"] == "y ~ lag_1"

    def test_save_sanitizes_model_name(self, sample_results_file, tmp_path):
        """save_model() produces a directory name without spaces, slashes, or ampersands."""
        job_id, _, results_tmp = sample_results_file
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        result = self._run_save(
            "Model with spaces & special/chars", job_id, results_tmp, saved_models_dir
        )

        model_id = result["id"]
        assert " " not in model_id
        assert "/" not in model_id
        assert "&" not in model_id


# ---------------------------------------------------------------------------
# GET /api/models/saved
# ---------------------------------------------------------------------------


class TestListSavedModels:
    """Tests for list_saved_models() route function."""

    def test_returns_empty_list_when_no_saved_models(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        from api.routes.models import list_saved_models

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(list_saved_models())

        assert result == []

    def test_returns_all_saved_models(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "coefficients": [], "stats": []}
        create_saved_model(saved_models_dir, "model_a", "Model A", results)
        create_saved_model(saved_models_dir, "model_b", "Model B", results)

        from api.routes.models import list_saved_models

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(list_saved_models())

        assert len(result) == 2

    def test_each_model_has_required_fields(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "coefficients": [], "stats": []}
        create_saved_model(saved_models_dir, "model_fields", "Field Test", results)

        from api.routes.models import list_saved_models

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(list_saved_models())

        assert len(result) == 1
        model = result[0]

        # All SavedModelMetadata fields should be present
        required_fields = [
            "id",
            "name",
            "model_type",
            "engine",
            "formula",
            "training_date",
            "metrics",
            "config",
            "file_size_bytes",
        ]
        model_dict = model.model_dump() if hasattr(model, "model_dump") else dict(model)
        for field in required_fields:
            assert field in model_dict, f"Missing field: {field}"

    def test_returns_correct_model_name(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "coefficients": [], "stats": []}
        create_saved_model(saved_models_dir, "sales_model", "Sales Forecast Model", results)

        from api.routes.models import list_saved_models

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(list_saved_models())

        assert result[0].name == "Sales Forecast Model"

    def test_file_size_is_positive(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [{"a": 1}], "coefficients": [], "stats": []}
        create_saved_model(saved_models_dir, "model_sz", "Size Test", results)

        from api.routes.models import list_saved_models

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(list_saved_models())

        assert result[0].file_size_bytes > 0


# ---------------------------------------------------------------------------
# POST /api/models/load
# ---------------------------------------------------------------------------


class TestLoadModel:
    """Tests for load_model() route function."""

    def test_load_returns_results(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [{"actuals": 10.0}], "stats": [{"rmse": 0.5}], "coefficients": []}
        create_saved_model(saved_models_dir, "model_load_001", "Load Test", results)

        from api.routes.models import load_model, LoadModelRequest

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(load_model(LoadModelRequest(model_id="model_load_001")))

        assert result["status"] == "ok"
        assert result["model_id"] == "model_load_001"
        assert result["results"]["outputs"][0]["actuals"] == 10.0

    def test_load_raises_404_for_nonexistent_model(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        from fastapi import HTTPException
        from api.routes.models import load_model, LoadModelRequest

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            with pytest.raises(HTTPException) as exc_info:
                run(load_model(LoadModelRequest(model_id="does-not-exist")))

        assert exc_info.value.status_code == 404

    def test_load_is_idempotent(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "stats": [], "coefficients": []}
        create_saved_model(saved_models_dir, "idempotent_model", "Idempotent", results)

        from api.routes.models import load_model, LoadModelRequest

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result1 = run(load_model(LoadModelRequest(model_id="idempotent_model")))
            result2 = run(load_model(LoadModelRequest(model_id="idempotent_model")))

        assert result1["results"] == result2["results"]


# ---------------------------------------------------------------------------
# DELETE /api/models/saved/{model_id}
# ---------------------------------------------------------------------------


class TestDeleteSavedModel:
    """Tests for delete_saved_model() route function."""

    def test_delete_removes_model_directory(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "stats": [], "coefficients": []}
        model_dir = create_saved_model(saved_models_dir, "model_del_001", "Delete Me", results)

        assert model_dir.exists()

        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(delete_saved_model("model_del_001"))

        assert result["status"] == "ok"
        assert not model_dir.exists()

    def test_delete_raises_404_for_missing_model(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        from fastapi import HTTPException
        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            with pytest.raises(HTTPException) as exc_info:
                run(delete_saved_model("nonexistent-model"))

        assert exc_info.value.status_code == 404

    def test_delete_leaves_other_models_intact(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "stats": [], "coefficients": []}
        create_saved_model(saved_models_dir, "model_gone", "Gone Model", results)
        keep_dir = create_saved_model(saved_models_dir, "model_keep", "Keep Model", results)

        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            run(delete_saved_model("model_gone"))

        # The kept model should still exist
        assert keep_dir.exists()
        assert not (saved_models_dir / "model_gone").exists()

    def test_delete_returns_ok_status(self, tmp_path):
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        results = {"outputs": [], "stats": [], "coefficients": []}
        create_saved_model(saved_models_dir, "confirm_del", "Confirm Delete", results)

        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            result = run(delete_saved_model("confirm_del"))

        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# Path Traversal Protection
# ---------------------------------------------------------------------------


class TestPathTraversalProtection:
    """Tests that path traversal attacks are rejected."""

    def test_delete_rejects_path_traversal_with_dotdot(self, tmp_path):
        """Path traversal with ../ should be rejected with 400 or 404."""
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        from fastapi import HTTPException
        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            with pytest.raises(HTTPException) as exc_info:
                run(delete_saved_model("../../etc/passwd"))

        # Should raise 400 (invalid path) or 404 (not found after resolution)
        assert exc_info.value.status_code in (400, 404)

    def test_delete_rejects_absolute_path(self, tmp_path):
        """Absolute path in model_id should be rejected."""
        saved_models_dir = tmp_path / "saved"
        saved_models_dir.mkdir()

        from fastapi import HTTPException
        from api.routes.models import delete_saved_model

        with patch("api.routes.models.SAVED_MODELS_DIR", saved_models_dir):
            with pytest.raises(HTTPException) as exc_info:
                run(delete_saved_model("/etc/passwd"))

        assert exc_info.value.status_code in (400, 404)
