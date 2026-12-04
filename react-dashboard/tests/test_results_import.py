"""Acceptance tests for POST /api/results/import (I8 / BR1).

The import endpoint accepts a result JSON payload, sanitizes it (non-finite
floats -> null, epoch-zero dates -> null), stores it to ``RESULTS_DIR`` and
makes it retrievable through the existing ``GET /api/results/{job_id}`` route.

These tests run against a temporary RESULTS_DIR so they never touch the real
results store, and they clear the module-level results cache so each GET reads
the freshly written file from disk.
"""

import math
import sys
from pathlib import Path

import pytest

# Add backend to path (same pattern as the other dashboard route tests).
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient backed by a temporary, isolated RESULTS_DIR."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # Point both the settings object and the route module's reference at tmp.
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    # Reset the module-level cache so reads come from disk, not stale memory.
    results_mod._results_cache.clear()

    from main import app

    yield TestClient(app)

    results_mod._results_cache.clear()


def _sample_result(extra=None):
    payload = {
        "outputs": [
            {
                "date": "2024-01-01",
                "actuals": 10.0,
                "fitted": 9.5,
                "residuals": 0.5,
                "split": "train",
                "model": "linear_reg",
                "wflow_id": "wf1",
                "model_id": "wf1 | linear_reg",
            }
        ],
        "coefficients": [{"model_id": "wf1 | linear_reg", "term": "x1", "estimate": 2.5}],
        "stats": [
            {
                "metric": "rmse",
                "value": 0.5,
                "split": "train",
                "model": "linear_reg",
                "wflow_id": "wf1",
                "model_id": "wf1 | linear_reg",
            }
        ],
        "metadata": {"tuning_method": "none"},
    }
    if extra:
        payload.update(extra)
    return payload


class TestImportRoundTrip:
    """POST then GET the same job_id (the core acceptance criterion)."""

    def test_post_then_get_returns_same_payload(self, client):
        job_id = "imported-job-1"
        payload = _sample_result()

        post_resp = client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": payload},
        )
        assert post_resp.status_code == 200, post_resp.text
        body = post_resp.json()
        assert body["job_id"] == job_id
        assert body["status"] == "imported"

        # The file was actually written to the (temp) RESULTS_DIR.
        assert (settings.RESULTS_DIR / f"{job_id}.json").exists()

        # Retrieve it back through the existing GET route.
        get_resp = client.get(f"/api/results/{job_id}")
        assert get_resp.status_code == 200, get_resp.text
        got = get_resp.json()
        assert got["outputs"] == payload["outputs"]
        assert got["coefficients"] == payload["coefficients"]
        # stats may be augmented by the load path, but the imported row survives.
        assert any(s.get("metric") == "rmse" and s.get("value") == 0.5 for s in got["stats"])

    def test_reimport_overwrites(self, client):
        job_id = "imported-job-upsert"
        client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": _sample_result()},
        )
        # Re-import with a different stat value.
        updated = _sample_result()
        updated["stats"][0]["value"] = 9.99
        resp = client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": updated},
        )
        assert resp.status_code == 200, resp.text

        got = client.get(f"/api/results/{job_id}").json()
        assert any(s.get("value") == 9.99 for s in got["stats"])


class TestImportBundle:
    """POST /api/results/import-bundle accepts inline save_result_bundle frames."""

    def test_inline_outputs_round_trip(self, client):
        job_id = "bundle-inline-1"
        payload = _sample_result()
        resp = client.post(
            "/api/results/import-bundle",
            json={
                "job_id": job_id,
                "outputs": payload["outputs"],
                "coefficients": payload["coefficients"],
                "stats": payload["stats"],
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["job_id"] == job_id
        assert body["status"] == "imported"
        assert (settings.RESULTS_DIR / f"{job_id}.json").exists()

        got = client.get(f"/api/results/{job_id}").json()
        assert got["outputs"] == payload["outputs"]
        assert got["source"] == "result_bundle"

    def test_missing_outputs_and_path_rejected(self, client):
        resp = client.post(
            "/api/results/import-bundle",
            json={"job_id": "bundle-empty"},
        )
        assert resp.status_code == 400

    def test_bundle_path_missing_dir_rejected(self, client):
        resp = client.post(
            "/api/results/import-bundle",
            json={"job_id": "bundle-missing-dir", "bundle_path": "/no/such/bundle"},
        )
        assert resp.status_code == 400


class TestSelectedFeaturesEndpoint:
    """GET /api/results/{job_id}/selected-features (R-X03)."""

    def test_empty_when_absent(self, client):
        job_id = "sf-empty"
        payload = _sample_result()
        client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": payload},
        )
        resp = client.get(f"/api/results/{job_id}/selected-features")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["job_id"] == job_id
        assert body["selected_features"] == {}

    def test_returns_stored_rollup(self, client):
        job_id = "sf-present"
        payload = _sample_result(
            extra={"selected_features": {"wf1": {"0_StepSelectLasso": ["x1", "x3"]}}}
        )
        client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": payload},
        )
        resp = client.get(f"/api/results/{job_id}/selected-features")
        assert resp.status_code == 200, resp.text
        assert resp.json()["selected_features"]["wf1"]["0_StepSelectLasso"] == ["x1", "x3"]


class TestImportSanitization:
    """Sanitization must run before persistence (no fabricated values)."""

    def test_epoch_zero_date_replaced_with_null(self, client):
        job_id = "imported-epoch"
        payload = _sample_result()
        # Inject a buggy epoch-zero date that the GET path would normally null.
        payload["outputs"].append(
            {
                "date": "1970-01-01T00:00:00.000000123",
                "actuals": 1.0,
                "fitted": 1.0,
                "split": "test",
                "model_id": "wf1 | linear_reg",
            }
        )
        resp = client.post(
            "/api/results/import",
            json={"job_id": job_id, "result_json": payload},
        )
        assert resp.status_code == 200, resp.text

        # Read the persisted file directly: the epoch date must be null on disk.
        import json

        stored = json.loads((settings.RESULTS_DIR / f"{job_id}.json").read_text())
        epoch_rows = [o for o in stored["outputs"] if o.get("split") == "test"]
        assert epoch_rows and epoch_rows[0]["date"] is None

    def test_nonfinite_floats_replaced_with_null(self):
        """NaN/Inf in a payload become null so the stored file is valid JSON.

        Note: bare NaN/Inf cannot travel over HTTP — both httpx (client) and
        Starlette (server) reject them as non-compliant JSON, and the frontend
        ``sanitizeResultJson`` already strips them to ``null`` before sending.
        The backend sanitizer is a defensive in-process guard, so we exercise it
        at the function level with real non-finite floats (no mocked output).
        """
        import json

        payload = _sample_result()
        payload["stats"].append(
            {
                "metric": "mape",
                "value": float("nan"),
                "split": "train",
                "model_id": "wf1 | linear_reg",
            }
        )
        payload["outputs"][0]["residuals"] = float("inf")
        payload["outputs"][0]["fitted"] = float("-inf")

        sanitized = results_mod._sanitize_result_json(payload)

        # Must serialize with the STRICT encoder (allow_nan=False) -> proves no
        # NaN/Inf survived. This raises if any non-finite float remains.
        dumped = json.dumps(sanitized, allow_nan=False)
        assert "NaN" not in dumped and "Infinity" not in dumped

        nan_stat = [s for s in sanitized["stats"] if s.get("metric") == "mape"][0]
        assert nan_stat["value"] is None
        assert sanitized["outputs"][0]["residuals"] is None
        assert sanitized["outputs"][0]["fitted"] is None
        # The original payload is left intact (sanitizer works on a copy).
        assert math.isnan(payload["stats"][-1]["value"])


class TestImportValidation:
    """Bad input is rejected before anything is written."""

    def test_path_traversal_job_id_rejected(self, client):
        resp = client.post(
            "/api/results/import",
            json={"job_id": "../../etc/passwd", "result_json": _sample_result()},
        )
        assert resp.status_code == 400

    def test_empty_job_id_rejected(self, client):
        resp = client.post(
            "/api/results/import",
            json={"job_id": "   ", "result_json": _sample_result()},
        )
        assert resp.status_code == 400

    def test_missing_fields_rejected_by_pydantic(self, client):
        # No result_json -> Pydantic 422 before the handler runs.
        resp = client.post("/api/results/import", json={"job_id": "x"})
        assert resp.status_code == 422
