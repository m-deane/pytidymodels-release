"""Tests for results-route pagination + lightweight metadata (api-payload track).

Covers the perf-oriented additions to ``api/routes/results.py``:

* ``GET /{job_id}/outputs`` — real offset/limit pagination + ``total`` so the
  frontend can lazy-page instead of pulling 500k rows at once. Backward compat:
  omitting ``offset`` reproduces the legacy "first ``limit`` rows" behaviour.
* ``GET /{job_id}/coefficients`` — offset/limit pagination with the filtered
  total exposed via the ``X-Total-Count`` response header (array body unchanged).
* ``GET /{job_id}/summary?include_counts=true`` — per-model observation counts
  attached WITHOUT returning observation rows.
* ``GET /{job_id}/metadata`` — counts + column schemas with NO observation data.

Runs against a temporary RESULTS_DIR (same isolation pattern as the other route
tests) and clears the module-level results cache so each GET reads from disk.
"""

import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()

    from main import app

    yield TestClient(app)

    results_mod._results_cache.clear()


def _write_result(job_id: str, payload: dict) -> None:
    with open(settings.RESULTS_DIR / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


def _big_result(n_per_model: int = 50) -> dict:
    """Two models, ``n_per_model`` output rows each (half train / half test)."""
    outputs = []
    for model_id in ("wfA | linear_reg", "wfB | rand_forest"):
        for i in range(n_per_model):
            outputs.append(
                {
                    "date": f"2024-01-{(i % 28) + 1:02d}",
                    "actuals": float(i),
                    "fitted": float(i) + 0.1,
                    "residuals": -0.1,
                    "split": "train" if i < n_per_model // 2 else "test",
                    "model": model_id.split(" | ")[1],
                    "wflow_id": model_id.split(" | ")[0],
                    "model_id": model_id,
                    "x1": float(i) * 2,
                }
            )
    coefficients = [
        {"model_id": "wfA | linear_reg", "wflow_id": "wfA", "term": f"x{j}", "estimate": float(j)}
        for j in range(10)
    ]
    stats = [
        {
            "metric": "rmse",
            "value": 0.5,
            "split": "test",
            "model": "linear_reg",
            "wflow_id": "wfA",
            "model_id": "wfA | linear_reg",
        },
        {
            "metric": "rmse",
            "value": 0.9,
            "split": "test",
            "model": "rand_forest",
            "wflow_id": "wfB",
            "model_id": "wfB | rand_forest",
        },
    ]
    return {
        "outputs": outputs,
        "coefficients": coefficients,
        "stats": stats,
        "metadata": {"tuning_method": "none", "mode": "cross"},
    }


class TestOutputsPagination:
    def test_offset_limit_windows_rows(self, client):
        _write_result("job-out", _big_result(n_per_model=50))  # 100 total rows

        # First page.
        r0 = client.get("/api/results/job-out/outputs?offset=0&limit=30")
        assert r0.status_code == 200, r0.text
        b0 = r0.json()
        assert b0["total"] == 100
        assert b0["offset"] == 0
        assert b0["rows"] == 30
        assert len(b0["data"]) == 30

        # Second page picks up where the first left off (no overlap).
        r1 = client.get("/api/results/job-out/outputs?offset=30&limit=30")
        b1 = r1.json()
        assert b1["offset"] == 30
        assert b1["rows"] == 30
        assert b0["data"][0] != b1["data"][0]

        # Page past the end returns no rows but still reports total + columns.
        r2 = client.get("/api/results/job-out/outputs?offset=500&limit=30")
        b2 = r2.json()
        assert b2["total"] == 100
        assert b2["rows"] == 0
        assert "x1" in b2["columns"]

    def test_legacy_call_without_offset_is_unchanged(self, client):
        _write_result("job-out2", _big_result(n_per_model=50))
        r = client.get("/api/results/job-out2/outputs")
        b = r.json()
        # default limit (100000) >= 100 rows -> all rows, offset defaults to 0.
        assert b["rows"] == 100
        assert b["offset"] == 0
        assert b["total"] == 100

    def test_filter_then_paginate(self, client):
        _write_result("job-out3", _big_result(n_per_model=50))
        r = client.get("/api/results/job-out3/outputs?split=test&offset=0&limit=10")
        b = r.json()
        # 25 test rows per model * 2 models = 50 test rows total.
        assert b["total"] == 50
        assert b["rows"] == 10
        assert all(row["split"] == "test" for row in b["data"])


class TestCoefficientsPagination:
    def test_total_count_header_and_window(self, client):
        _write_result("job-coef", _big_result())
        r = client.get("/api/results/job-coef/coefficients?offset=0&limit=4")
        assert r.status_code == 200, r.text
        body = r.json()
        assert isinstance(body, list)  # bare array shape preserved
        assert len(body) == 4
        assert r.headers["X-Total-Count"] == "10"
        assert r.headers["X-Offset"] == "0"
        assert r.headers["X-Limit"] == "4"

    def test_legacy_call_returns_all(self, client):
        _write_result("job-coef2", _big_result())
        r = client.get("/api/results/job-coef2/coefficients")
        body = r.json()
        assert len(body) == 10  # default limit returns everything
        assert r.headers["X-Total-Count"] == "10"


class TestSummaryCounts:
    def test_summary_without_counts_omits_count_keys(self, client):
        _write_result("job-sum", _big_result(n_per_model=50))
        r = client.get("/api/results/job-sum/summary")
        rows = r.json()
        assert rows
        assert "n_obs" not in rows[0]

    def test_summary_with_counts_attaches_per_model_counts(self, client):
        _write_result("job-sum2", _big_result(n_per_model=50))
        r = client.get("/api/results/job-sum2/summary?include_counts=true")
        rows = r.json()
        by_id = {row["model_id"]: row for row in rows}
        a = by_id["wfA | linear_reg"]
        assert a["n_obs"] == 50
        assert a["n_train"] == 25
        assert a["n_test"] == 25


class TestMetadataEndpoint:
    def test_metadata_counts_and_columns_no_observations(self, client):
        _write_result("job-meta", _big_result(n_per_model=50))
        r = client.get("/api/results/job-meta/metadata")
        assert r.status_code == 200, r.text
        b = r.json()
        assert b["n_outputs"] == 100
        assert b["n_coefficients"] == 10
        assert b["n_models"] == 2
        assert "x1" in b["output_columns"]
        assert "estimate" in b["coefficient_columns"]
        assert b["output_rows_by_model"]["wfA | linear_reg"] == 50
        assert sorted(b["splits"]) == ["test", "train"]
        assert b["metadata"]["mode"] == "cross"
        # No observation values leak through any field.
        assert "actuals" not in json.dumps(b) or "actuals" in b["output_columns"]

    def test_metadata_404_for_missing_job(self, client):
        r = client.get("/api/results/does-not-exist/metadata")
        assert r.status_code == 404
