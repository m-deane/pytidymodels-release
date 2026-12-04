"""Server-free unit tests for workflow route quick wins #9 and #10.

#9 — ``_evict_stale_jobs`` must only rewrite the JSON sidecar when an
     eviction actually mutated the store (no write on the common path).
#10 — ``estimate_runtime`` is model-type aware (TS >> sklearn), surcharges
     SHAP for non-TS models, GIL-caps parallelism for TS-heavy sets, and
     emits a loud ``warning`` only when tuning blows up the grid.

Run:
    cd react-dashboard && python -m pytest tests/test_jobs_persist_and_estimate.py -v
"""

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import patch

# Backend on the path so ``api.routes.workflow`` imports resolve.
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

import api.routes.workflow as workflow_mod  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_job(created: float) -> dict:
    return {
        "status": "completed",
        "progress": 100,
        "_created_monotonic": created,
        "results": None,
    }


def _base_payload(
    *, models: list, tunable: bool = False, n_jobs: int = 4, generate_shap: bool = False
) -> dict:
    """Minimal valid WorkflowConfig payload for estimate_runtime."""
    return {
        "data_file_id": "f1",
        "column_roles": {"target": "y", "predictors": ["x"], "date": "date"},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "grid", "grid_levels": 5},
        "cv": {"type": "time_series_cv", "slices": 5},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": n_jobs, "random_seed": 42, "generate_shap": generate_shap},
    }


def _model(model_type: str, *, tunable: bool = False) -> dict:
    param = {"type": "tune", "range": [0.01, 1.0]} if tunable else {"type": "fixed", "value": 0.1}
    return {
        "name": model_type,
        "model_type": model_type,
        "engine": "sklearn",
        "params": {"penalty": param},
    }


def _estimate(payload: dict):
    wf = workflow_mod.WorkflowConfig(**payload)
    return asyncio.run(workflow_mod.estimate_runtime(wf))


# ---------------------------------------------------------------------------
# Quick win #9 — eviction-only persistence
# ---------------------------------------------------------------------------


class TestEvictStaleJobsPersistence:
    def setup_method(self):
        # Snapshot and clear the module-level store so tests are isolated.
        self._saved = dict(workflow_mod._jobs)
        workflow_mod._jobs.clear()

    def teardown_method(self):
        workflow_mod._jobs.clear()
        workflow_mod._jobs.update(self._saved)

    def test_no_persist_when_nothing_to_evict(self):
        """Common path: a few fresh jobs, store under the cap -> no write."""
        now = time.time()
        for i in range(3):
            workflow_mod._jobs[f"j{i}"] = _make_job(now)

        with patch.object(workflow_mod, "_persist_jobs") as spy:
            workflow_mod._evict_stale_jobs()
            spy.assert_not_called()

        # Nothing was evicted.
        assert len(workflow_mod._jobs) == 3

    def test_persist_when_ttl_eviction_happens(self):
        """A stale (past-TTL) job is evicted -> exactly one write."""
        now = time.time()
        workflow_mod._jobs["fresh"] = _make_job(now)
        workflow_mod._jobs["stale"] = _make_job(now - workflow_mod._JOB_TTL_SECONDS - 100)

        with patch.object(workflow_mod, "_persist_jobs") as spy:
            workflow_mod._evict_stale_jobs()
            spy.assert_called_once()

        assert "stale" not in workflow_mod._jobs
        assert "fresh" in workflow_mod._jobs

    def test_persist_when_size_cap_eviction_happens(self):
        """Pushing the store to the size cap forces an oldest-first eviction."""
        now = time.time()
        # Fill to exactly the cap; the while-loop evicts down to _MAX_JOBS - 1
        # so that the caller can insert one more.
        for i in range(workflow_mod._MAX_JOBS):
            # Stagger creation so popitem(last=False) order is deterministic.
            workflow_mod._jobs[f"j{i}"] = _make_job(now)

        with patch.object(workflow_mod, "_persist_jobs") as spy:
            workflow_mod._evict_stale_jobs()
            spy.assert_called_once()

        assert len(workflow_mod._jobs) == workflow_mod._MAX_JOBS - 1


# ---------------------------------------------------------------------------
# Quick win #10 — realistic estimate
# ---------------------------------------------------------------------------


class TestEstimateRuntime:
    def test_ts_heavy_estimate_larger_than_fast_sklearn(self):
        """Same shape, TS models vs fast sklearn models -> TS is bigger."""
        ts = _estimate(_base_payload(models=[_model("arima_reg"), _model("prophet_reg")]))
        fast = _estimate(_base_payload(models=[_model("linear_reg"), _model("glm")]))
        assert ts.estimated_minutes > fast.estimated_minutes
        # Meaningfully larger, not a rounding wobble.
        assert ts.estimated_minutes >= fast.estimated_minutes * 3

    def test_warning_set_only_when_tuning(self):
        tuned = _estimate(_base_payload(models=[_model("linear_reg", tunable=True)]))
        plain = _estimate(_base_payload(models=[_model("linear_reg", tunable=False)]))
        assert tuned.warning is not None
        assert tuned.grid_size > 1
        assert plain.warning is None
        assert plain.grid_size == 1

    def test_shap_surcharge_increases_sklearn_estimate(self):
        with_shap = _estimate(_base_payload(models=[_model("linear_reg")], generate_shap=True))
        without = _estimate(_base_payload(models=[_model("linear_reg")], generate_shap=False))
        assert with_shap.estimated_minutes > without.estimated_minutes

    def test_shap_does_not_surcharge_ts_models(self):
        """TS raw-path engines don't support SHAP -> no surcharge applied."""
        with_shap = _estimate(_base_payload(models=[_model("arima_reg")], generate_shap=True))
        without = _estimate(_base_payload(models=[_model("arima_reg")], generate_shap=False))
        assert with_shap.estimated_minutes == without.estimated_minutes

    def test_n_jobs_zero_matches_sequential(self):
        """n_jobs=0 is sequential, matching loky. It must not look like -1."""
        models = [_model("linear_reg"), _model("glm")]
        zero = _estimate(_base_payload(models=models, n_jobs=0))
        one = _estimate(_base_payload(models=models, n_jobs=1))
        every_core = _estimate(_base_payload(models=models, n_jobs=-1))
        assert zero.estimated_minutes == one.estimated_minutes
        assert every_core.estimated_minutes < one.estimated_minutes

    def test_existing_fields_preserved(self):
        est = _estimate(_base_payload(models=[_model("linear_reg")]))
        assert est.total_workflows == 1
        assert est.total_folds == 5
        assert est.grid_size == 1
        assert est.estimated_minutes >= 0.0
