"""Regression tests for ultra review 2026-06-10 dashboard findings (doc 04).

Covers the backend halves of:
- H6: /workflow/validate pre-flights the time-series CV row requirement
  against the actual dataset (error when the CV pass would run, warning
  otherwise) instead of failing at run time with a clipped toast.
- M2: a cancelled job is never overwritten to completed/failed by the
  still-running executor thread (workflow.py B1).
- M3: POST /recipes/bake validates file_id (path traversal, recipes.py B2).
"""

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

# Add backend to path (same pattern as the other dashboard route tests).
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.workflow as workflow_mod  # noqa: E402
from api.routes.data import _data_cache  # noqa: E402
from config import settings  # noqa: E402


def _run(coro):
    """Run a coroutine WITHOUT tearing down the main-thread default loop.

    ``asyncio.run`` closes and unsets the default event loop, which breaks
    later test files in the same session that still use the legacy
    ``asyncio.get_event_loop().run_until_complete`` pattern
    (test_models_save_load.py). Keep a live default loop set instead.
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient backed by temporary UPLOAD_DIR / RESULTS_DIR."""
    upload_dir = tmp_path / "uploads"
    results_dir = tmp_path / "results"
    upload_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    # Keep job persistence inside the tmp dir.
    monkeypatch.setattr(workflow_mod, "_JOBS_FILE", results_dir / "_jobs.json")

    from main import app

    yield TestClient(app)


def _daily_df(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            "x": range(n_rows),
            "y": [i * 0.5 for i in range(n_rows)],
        }
    )


def _workflow_payload(
    file_id: str, *, tunable: bool, cv_initial="12 months", cv_assess="3 months"
) -> dict:
    """Minimal valid WorkflowConfig payload mirroring the dashboard serializer."""
    penalty = {"type": "tune", "range": [0.01, 1.0]} if tunable else {"type": "fixed", "value": 0.1}
    return {
        "data_file_id": file_id,
        "column_roles": {"target": "y", "predictors": ["x"], "date": "date"},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
        "models": [
            {
                "name": "linear_reg",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {"penalty": penalty},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "grid"},
        "cv": {
            "type": "time_series_cv",
            "initial": cv_initial,
            "assess": cv_assess,
            "skip": "1 months",
            "slices": 5,
            "cumulative": True,
        },
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "random_seed": 42},
    }


# ============================================================================
# H6 — CV row-requirement pre-flight in /workflow/validate
# ============================================================================


class TestCvPreflightValidation:
    def test_insufficient_rows_with_tunables_is_blocking_error(self, client):
        """U2 reference scenario: 200 daily rows vs 12mo+3mo = 450 required."""
        _data_cache["h6_small"] = _daily_df(200)
        try:
            resp = client.post(
                "/api/workflow/validate",
                json=_workflow_payload("h6_small", tunable=True),
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["valid"] is False
            cv_errors = [e for e in body["errors"] if "cannot create any folds" in e]
            assert cv_errors, f"expected CV pre-flight error, got: {body['errors']}"
            # The exact numbers from the runtime failure must appear up front.
            assert "450" in cv_errors[0]
            assert "200 rows" in cv_errors[0]
        finally:
            _data_cache.pop("h6_small", None)

    def test_insufficient_rows_without_cv_pass_is_warning_not_error(self, client):
        """req2: a walk-forward run (cv.type='time_series_cv') must validate even
        without tunables — the executor's CV pass is no longer gated off for
        time_series_cv. An impossible CV config therefore blocks (error), not
        merely warns."""
        _data_cache["h6_warn"] = _daily_df(200)
        try:
            resp = client.post(
                "/api/workflow/validate",
                json=_workflow_payload("h6_warn", tunable=False),
            )
            body = resp.json()
            assert any("cannot create any folds" in e for e in body["errors"])
            assert not any("cannot create any folds" in w for w in body["warnings"])
        finally:
            _data_cache.pop("h6_warn", None)

    def test_sufficient_rows_pass_clean(self, client):
        _data_cache["h6_big"] = _daily_df(1000)
        try:
            resp = client.post(
                "/api/workflow/validate",
                json=_workflow_payload("h6_big", tunable=True),
            )
            body = resp.json()
            assert not any("cannot create any folds" in e for e in body["errors"])
            assert not any("cannot create any folds" in w for w in body["warnings"])
        finally:
            _data_cache.pop("h6_big", None)

    def test_row_count_windows_validated_without_period_parsing(self, client):
        """Integer (row-based) windows are checked directly."""
        _data_cache["h6_rows"] = _daily_df(200)
        try:
            resp = client.post(
                "/api/workflow/validate",
                json=_workflow_payload("h6_rows", tunable=True, cv_initial=360, cv_assess=90),
            )
            body = resp.json()
            assert body["valid"] is False
            assert any("cannot create any folds" in e and "450" in e for e in body["errors"])
        finally:
            _data_cache.pop("h6_rows", None)


class TestCvRowRequirementHelper:
    def test_returns_none_without_data(self):
        wf = workflow_mod.WorkflowConfig(**_workflow_payload("x", tunable=False))
        assert workflow_mod._cv_row_requirement(wf, None) is None

    def test_returns_none_when_period_strings_lack_date_column(self):
        wf = workflow_mod.WorkflowConfig(**_workflow_payload("x", tunable=False))
        df = pd.DataFrame({"a": range(50), "y": range(50)})
        wf.column_roles.pop("date", None)
        assert workflow_mod._cv_row_requirement(wf, df) is None

    def test_computes_requirement_for_daily_data(self):
        wf = workflow_mod.WorkflowConfig(**_workflow_payload("x", tunable=False))
        result = workflow_mod._cv_row_requirement(wf, _daily_df(200))
        assert result is not None
        required, n_rows, initial_rows, assess_rows = result
        assert (required, n_rows) == (450, 200)
        assert (initial_rows, assess_rows) == (360, 90)


# ============================================================================
# M2 — cancelled jobs are never overwritten by the executor
# ============================================================================


def _seed_job(job_id: str, status: str = "pending") -> dict:
    job = {
        "status": status,
        "progress": 0,
        "workflow": {},
        "created_at": "2026-06-12T00:00:00",
        "_created_monotonic": 0,
        "started_at": None,
        "completed_at": None,
        "error": None,
        "results": None,
    }
    with workflow_mod._jobs_lock:
        workflow_mod._jobs[job_id] = job
    return job


def _fake_results() -> dict:
    return {
        "workflow_errors": [],
        "stats": [{"metric": "rmse", "value": 1.0}],
        "outputs": [],
        "coefficients": [],
        "model_stats": [],
        "metadata": {},
    }


@pytest.fixture
def m2_env(tmp_path, monkeypatch):
    """Isolated UPLOAD/RESULTS dirs + a real data file for the executor path."""
    upload_dir = tmp_path / "uploads"
    results_dir = tmp_path / "results"
    upload_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workflow_mod, "_JOBS_FILE", results_dir / "_jobs.json")
    _daily_df(50).to_csv(upload_dir / "m2data.csv", index=False)
    yield
    # Drop any jobs the tests created.
    with workflow_mod._jobs_lock:
        for jid in [j for j in workflow_mod._jobs if j.startswith("m2-")]:
            workflow_mod._jobs.pop(jid, None)


class TestCancelStatusNotOverwritten:
    def _config(self) -> "workflow_mod.WorkflowConfig":
        return workflow_mod.WorkflowConfig(**_workflow_payload("m2data", tunable=False))

    def test_cancel_before_start_short_circuits(self, m2_env):
        job = _seed_job("m2-pre", status="cancelled")
        _run(workflow_mod._execute_workflow("m2-pre", self._config()))
        assert job["status"] == "cancelled"
        assert job["started_at"] is None  # never flipped to running

    def test_cancel_during_run_not_overwritten_to_completed(self, m2_env, monkeypatch):
        """The original B1 race: cancel lands while the executor thread is
        running; the executor finishes successfully and previously stamped
        the job back to 'completed'."""
        job = _seed_job("m2-mid")

        def fake_executor(
            data_path, config, results_dir, job_id, progress_callback, cancel_check=None
        ):
            # Simulate DELETE /workflow/cancel arriving mid-execution.
            with workflow_mod._jobs_lock:
                workflow_mod._jobs[job_id]["status"] = "cancelled"
                workflow_mod._jobs[job_id]["completed_at"] = "2026-06-12T00:00:01"
            return _fake_results()

        monkeypatch.setattr(workflow_mod, "execute_workflow_sync", fake_executor)
        _run(workflow_mod._execute_workflow("m2-mid", self._config()))
        assert job["status"] == "cancelled"
        assert job.get("results_summary") is None

    def test_cancel_during_run_not_overwritten_to_failed(self, m2_env, monkeypatch):
        """Cancelled job stays cancelled even when the executor raises."""
        job = _seed_job("m2-raise")

        def fake_executor(
            data_path, config, results_dir, job_id, progress_callback, cancel_check=None
        ):
            with workflow_mod._jobs_lock:
                workflow_mod._jobs[job_id]["status"] = "cancelled"
            raise RuntimeError("boom after cancel")

        monkeypatch.setattr(workflow_mod, "execute_workflow_sync", fake_executor)
        _run(workflow_mod._execute_workflow("m2-raise", self._config()))
        assert job["status"] == "cancelled"
        assert job["error"] is None

    def test_uncancelled_run_still_completes(self, m2_env, monkeypatch):
        """Control: the guard must not affect normal completion."""
        job = _seed_job("m2-ok")
        monkeypatch.setattr(
            workflow_mod,
            "execute_workflow_sync",
            lambda *args, **kwargs: _fake_results(),
        )
        _run(workflow_mod._execute_workflow("m2-ok", self._config()))
        assert job["status"] == "completed"
        assert job["progress"] == 100

    def test_uncancelled_failure_still_marked_failed(self, m2_env, monkeypatch):
        """Control: genuine failures still surface as failed."""
        job = _seed_job("m2-fail")

        def fake_executor(*args, **kwargs):
            raise RuntimeError("genuine failure")

        monkeypatch.setattr(workflow_mod, "execute_workflow_sync", fake_executor)
        _run(workflow_mod._execute_workflow("m2-fail", self._config()))
        assert job["status"] == "failed"
        assert "genuine failure" in job["error"]


# ============================================================================
# M3 — path traversal blocked in POST /recipes/bake
# ============================================================================


class TestBakePathTraversal:
    @staticmethod
    def _bake_payload(file_id: str) -> dict:
        return {
            "file_id": file_id,
            "formula": "y ~ x",
            "steps": [],
            "max_rows": 5,
        }

    def test_parent_traversal_rejected(self, client, tmp_path):
        # A secret file OUTSIDE the upload dir that traversal would reach.
        secret = tmp_path / "secret.csv"
        secret.write_text("date,x,y\n2024-01-01,1,2\n2024-01-02,2,3\n2024-01-03,3,4\n")

        resp = client.post("/api/recipes/bake", json=self._bake_payload("../secret"))
        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert "invalid characters" in detail.lower() or "invalid" in detail.lower()

    def test_absolute_path_rejected(self, client):
        resp = client.post("/api/recipes/bake", json=self._bake_payload("/etc/passwd"))
        assert resp.status_code == 400

    def test_backslash_traversal_rejected(self, client):
        resp = client.post("/api/recipes/bake", json=self._bake_payload("..\\..\\secret"))
        assert resp.status_code == 400

    def test_empty_file_id_rejected(self, client):
        resp = client.post("/api/recipes/bake", json=self._bake_payload("  "))
        assert resp.status_code == 400

    def test_valid_missing_id_returns_friendly_error(self, client):
        resp = client.post("/api/recipes/bake", json=self._bake_payload("does-not-exist"))
        assert resp.status_code == 200
        assert "Data not found" in (resp.json().get("error") or "")

    def test_valid_file_id_still_bakes(self, client):
        df = _daily_df(30)
        df.to_csv(settings.UPLOAD_DIR / "bakeok.csv", index=False)
        resp = client.post("/api/recipes/bake", json=self._bake_payload("bakeok"))
        assert resp.status_code == 200
        body = resp.json()
        assert body.get("error") is None
        assert body["row_count_before"] == 30
        assert any(c["name"] == "x" for c in body["columns"])
