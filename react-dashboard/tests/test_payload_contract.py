"""Run-payload + WebSocket-message contract tests (dashboard review 2026-07-02).

Two contract surfaces are guarded here:

E2 — WorkflowConfig round-trip. A representative FULL payload, transcribed
exactly as the frontend serializer emits it (workflowExecutionService.ts
``convertToAPIConfig``), is fed through ``WorkflowConfig(**payload).model_dump()``.
The test asserts every top-level key and every listed nested key survives the
round-trip. Pydantic silently DROPS any key that isn't a declared field (no
``extra='allow'``), so a stripped key is exactly how C3 (nan_handling), C6
(cv.slices) and C8 (cv.enabled / cv.include_cv_metrics) each shipped a UI that
lied about what the run would do. This test is the standing guard for that whole
drift class: a future UI key that isn't declared on the Pydantic model fails here
instead of silently no-op'ing at run time. Adding a future key is a one-line
addition to FULL_PAYLOAD plus one line in EXPECTED_NESTED_KEYS / TOP_LEVEL_KEYS.

C9 — WebSocket message shape. ``_execute_workflow`` must emit a ``workflow_start``
message carrying {type, workflow, index, total} (the frontend's onWorkflowStart
reads data.workflow/index/total and computes a progress fraction — the old
{type,total}-only message produced NaN), and a ``workflow_complete`` message as
the run finishes (a frontend case that was previously dead because the backend
never emitted it).
"""

import asyncio
import copy
import sys
from pathlib import Path

import pandas as pd
import pytest

# Add backend to path (same pattern as the other dashboard route tests).
backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

import api.routes.workflow as workflow_mod  # noqa: E402
from api.routes.workflow import WorkflowConfig  # noqa: E402
from config import settings  # noqa: E402

# ---------------------------------------------------------------------------
# Representative FULL payload — mirrors workflowExecutionService.ts
# convertToAPIConfig field-for-field. Keep this in sync with that serializer;
# a new UI-sent key is a one-line addition here + one line in the expected-keys
# tables below.
# ---------------------------------------------------------------------------
FULL_PAYLOAD = {
    "data_file_id": "testdata",
    "column_roles": {
        "target": "sales",
        "predictors": ["price_index", "promo_intensity"],
        "date": "date",
        "group": "store",
        "exclude": ["id_col"],
        "excluded_groups": ["store_99"],
    },
    # Explicit-date split branch (useExplicitDates + all four boundaries).
    "split_config": {
        "type": "initial_time_split",
        "train_start": "2020-01-01",
        "train_end": "2022-12-31",
        "test_start": "2023-01-01",
        "test_end": "2023-12-31",
    },
    "recipes": [
        {
            "name": "recipe_1",
            "formula": "sales ~ .",
            "steps": [
                # Explicit per-step column pick — serializeStepColumns emits
                # {columns: [...]} (C2 territory; must survive as-is).
                {
                    "type": "step_lag",
                    "columns": {"columns": ["price_index"]},
                    "params": {"lags": [1, 7]},
                },
                {
                    "type": "step_normalize",
                    "columns": {"selector": "all_numeric_predictors"},
                    "params": {},
                },
            ],
        }
    ],
    "models": [
        {
            "name": "linear_reg",
            "model_type": "linear_reg",
            "engine": "sklearn",
            "params": {
                "penalty": {"type": "tune", "range": [0.01, 1.0], "scale": "log"},
                "mixture": {"type": "fixed", "value": 0.5},
            },
        }
    ],
    "workflow_set": {
        "mode": "cross",
        "fit_mode": "nested",
        "group_column": "store",
        "per_group_prep": True,
        "pre_prep_recipes": False,
        "min_group_size": 30,
        "allow_pooled_fallback": False,
        "flatten_folds": False,
    },
    # All tuning knobs for all 7 methods travel in a single object regardless of
    # the selected method (convertToAPIConfig always sends the full set).
    "tuning": {
        "method": "grid",
        "grid_levels": 5,
        "max_iterations": 50,
        "race_burn_in": 4,
        "race_confidence": 0.05,
        "race_min_margin": 0.05,
        "sim_anneal_restart": True,
        "sim_anneal_cooling": 0.9,
        "genetic_population_size": 50,
        "genetic_crossover_rate": 0.8,
        "genetic_mutation_rate": 0.1,
        "genetic_elite_count": 2,
        "genetic_selection": "tournament",
        "genetic_crossover": "uniform",
        "max_grid_size": 50,
        "enforce_max_grid_size": True,
    },
    "cv": {
        "type": "time_series_cv",
        # C8 opt-in flags — walk-forward validation on, CV metrics requested.
        "enabled": True,
        "include_cv_metrics": True,
        "initial": "12 months",
        "assess": "3 months",
        "skip": "1 months",
        "slices": 5,  # C6 — validated but was never forwarded
        "cumulative": True,
        "v": 10,
    },
    "metrics": {
        "primary": "mae",  # C7 — must at least survive the wire
        "all": ["rmse", "mae", "rsq", "smape"],
    },
    "execution": {
        "n_jobs": 1,
        "random_seed": 42,
        "save_intermediate": False,
        "generate_shap": True,
        "conformal_intervals": True,
        "conformal_alpha": 0.05,
        "conformal_method": "auto",
        "verbose": True,
        "suppress_warnings": False,
        "show_progress": False,
    },
    # C3 — collected by the Data page, previously stripped by Pydantic.
    "nan_handling": {
        "enabled": True,
        "strategy": "truncate_and_drop",
        "target_column": "sales",
        "date_column": "date",
    },
}


# Every top-level key the UI serializer sends. A stripped key here would mean an
# entire config block silently vanished.
TOP_LEVEL_KEYS = [
    "data_file_id",
    "column_roles",
    "split_config",
    "recipes",
    "models",
    "workflow_set",
    "tuning",
    "cv",
    "metrics",
    "execution",
    "nan_handling",
]

# Nested keys that must survive the round-trip, per config block. The typed
# sub-models (CVConfig, WorkflowSetConfig, ExecutionConfig, NaNHandlingConfig,
# MetricsConfig, TuningConfig) are where undeclared keys get silently dropped;
# column_roles / split_config are Dict[str, Any] pass-throughs (no stripping) but
# are documented here for completeness. Adding a future UI key is a one-line edit.
EXPECTED_NESTED_KEYS = {
    "column_roles": [
        "target",
        "predictors",
        "date",
        "group",
        "exclude",
        "excluded_groups",
    ],
    "split_config": [
        "type",
        "train_start",
        "train_end",
        "test_start",
        "test_end",
    ],
    "workflow_set": [
        "mode",
        "fit_mode",
        "group_column",
        "per_group_prep",
        "pre_prep_recipes",
        "min_group_size",
        "allow_pooled_fallback",
        "flatten_folds",
    ],
    "tuning": [
        "method",
        "grid_levels",
        "max_iterations",
        "race_burn_in",
        "race_confidence",
        "race_min_margin",
        "sim_anneal_restart",
        "sim_anneal_cooling",
        "genetic_population_size",
        "genetic_crossover_rate",
        "genetic_mutation_rate",
        "genetic_elite_count",
        "genetic_selection",
        "genetic_crossover",
        "max_grid_size",
        "enforce_max_grid_size",
    ],
    "cv": [
        "type",
        "enabled",
        "include_cv_metrics",
        "initial",
        "assess",
        "skip",
        "slices",
        "cumulative",
        "v",
    ],
    "metrics": ["primary", "all"],
    "execution": [
        "n_jobs",
        "random_seed",
        "save_intermediate",
        "generate_shap",
        "conformal_intervals",
        "conformal_alpha",
        "conformal_method",
        "verbose",
        "suppress_warnings",
        "show_progress",
    ],
    "nan_handling": ["enabled", "strategy", "target_column", "date_column"],
}

# The 7 tuning methods the store's tuningMethod union offers (excluding 'none').
TUNING_METHODS = [
    "grid",
    "random",
    "bayes",
    "race_anova",
    "race_win_loss",
    "sim_anneal",
    "genetic",
]


def _dump(payload: dict) -> dict:
    """Round-trip a payload through the Pydantic contract and dump it back."""
    return WorkflowConfig(**payload).model_dump()


# ============================================================================
# E2 — WorkflowConfig round-trip retains every UI-sent key
# ============================================================================
class TestPayloadRoundTrip:
    def test_all_top_level_keys_survive(self):
        dumped = _dump(FULL_PAYLOAD)
        for key in TOP_LEVEL_KEYS:
            assert key in dumped, f"top-level key '{key}' stripped by WorkflowConfig"

    @pytest.mark.parametrize("block", sorted(EXPECTED_NESTED_KEYS))
    def test_nested_keys_survive(self, block):
        dumped = _dump(FULL_PAYLOAD)
        assert block in dumped
        for key in EXPECTED_NESTED_KEYS[block]:
            assert key in dumped[block], (
                f"nested key '{block}.{key}' stripped by the Pydantic round-trip "
                f"(a UI-sent field is not declared on the model)"
            )

    def test_drift_class_values_preserved(self):
        """The specific C3/C6/C7/C8 keys must round-trip with their VALUES, not
        just their names — this is the exact failure each finding described."""
        dumped = _dump(FULL_PAYLOAD)
        # C3 — nan_handling reaches the executor with the chosen strategy.
        assert dumped["nan_handling"]["enabled"] is True
        assert dumped["nan_handling"]["strategy"] == "truncate_and_drop"
        assert dumped["nan_handling"]["target_column"] == "sales"
        assert dumped["nan_handling"]["date_column"] == "date"
        # C8 — walk-forward opt-in flags survive so should_run_cv_metrics sees them.
        assert dumped["cv"]["enabled"] is True
        assert dumped["cv"]["include_cv_metrics"] is True
        # C6 — slice control survives.
        assert dumped["cv"]["slices"] == 5
        # C7 — the primary metric survives the wire.
        assert dumped["metrics"]["primary"] == "mae"

    def test_explicit_step_columns_preserved(self):
        """A user's explicit per-step column pick must not be flattened away in
        the config the executor receives (adjacent to C2)."""
        dumped = _dump(FULL_PAYLOAD)
        step = dumped["recipes"][0]["steps"][0]
        assert step["type"] == "step_lag"
        assert step["columns"] == {"columns": ["price_index"]}
        assert step["params"] == {"lags": [1, 7]}

    def test_model_param_spec_preserved(self):
        dumped = _dump(FULL_PAYLOAD)
        params = dumped["models"][0]["params"]
        assert params["penalty"] == {"type": "tune", "range": [0.01, 1.0], "scale": "log"}
        assert params["mixture"] == {"type": "fixed", "value": 0.5}

    @pytest.mark.parametrize("method", TUNING_METHODS)
    def test_all_tuning_methods_round_trip(self, method):
        """Every one of the 7 tuning methods must survive, and the full knob set
        travels regardless of which method is selected."""
        payload = copy.deepcopy(FULL_PAYLOAD)
        payload["tuning"]["method"] = method
        dumped = _dump(payload)
        assert dumped["tuning"]["method"] == method
        for knob in EXPECTED_NESTED_KEYS["tuning"]:
            assert knob in dumped["tuning"]

    def test_nan_handling_optional_when_absent(self):
        """A run WITHOUT nan_handling still round-trips (field is Optional=None),
        so the default no-op path is preserved for users who never touch it."""
        payload = copy.deepcopy(FULL_PAYLOAD)
        payload.pop("nan_handling")
        dumped = _dump(payload)
        assert dumped["nan_handling"] is None

    def test_cv_opt_in_none_when_absent(self):
        """cv.enabled / include_cv_metrics default to None (the executor's
        neither-True-nor-False middle ground) when the UI omits them, rather than
        forcing CV on or off."""
        payload = copy.deepcopy(FULL_PAYLOAD)
        payload["cv"].pop("enabled")
        payload["cv"].pop("include_cv_metrics")
        dumped = _dump(payload)
        assert dumped["cv"]["enabled"] is None
        assert dumped["cv"]["include_cv_metrics"] is None


# ============================================================================
# C9 — WebSocket workflow_start / workflow_complete message shape
# ============================================================================
def _run(coro):
    """Drive a coroutine without tearing down the default loop (mirrors the
    helper in test_dashboard_ux_fixes.py so later files in the session are
    unaffected)."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def _seed_job(job_id: str, workflow: WorkflowConfig) -> None:
    workflow_mod._jobs[job_id] = {
        "status": "pending",
        "progress": 0,
        "workflow": workflow.model_dump(),
        "created_at": "2026-07-04T00:00:00",
        "_created_monotonic": 0.0,
        "started_at": None,
        "completed_at": None,
        "error": None,
        "results": None,
    }


@pytest.fixture
def ws_env(tmp_path, monkeypatch):
    """Isolated dirs + a captured _notify_subscribers so we can assert on the
    exact WS messages _execute_workflow emits."""
    upload_dir = tmp_path / "uploads"
    results_dir = tmp_path / "results"
    upload_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(workflow_mod, "_JOBS_FILE", results_dir / "_jobs.json")

    # A data file must exist for _execute_workflow to proceed past the guard.
    pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "price_index": range(30),
            "promo_intensity": range(30),
            "sales": [i * 0.5 for i in range(30)],
        }
    ).to_csv(upload_dir / "testdata.csv", index=False)

    captured: list = []

    async def _capture(job_id, message):
        captured.append(message)

    monkeypatch.setattr(workflow_mod, "_notify_subscribers", _capture)
    return captured


def _single_workflow_config() -> WorkflowConfig:
    payload = copy.deepcopy(FULL_PAYLOAD)
    # Single recipe × single model → total_workflows == 1.
    return WorkflowConfig(**payload)


def test_workflow_start_and_complete_message_shape(ws_env, monkeypatch):
    captured = ws_env

    def _fake_exec(*_args, **_kwargs):
        return {
            "workflow_errors": [],
            "stats": [{"metric": "rmse", "value": 1.0, "split": "train"}],
            "model_stats": [{"wflow_id": "recipe_1_linear_reg"}],
            "outputs": [],
            "coefficients": [],
            "metadata": {},
        }

    monkeypatch.setattr(workflow_mod, "execute_workflow_sync", _fake_exec)

    wf = _single_workflow_config()
    job_id = "job-c9-ok"
    _seed_job(job_id, wf)
    try:
        _run(workflow_mod._execute_workflow(job_id, wf, pool=None))
    finally:
        workflow_mod._jobs.pop(job_id, None)

    types = [m["type"] for m in captured]
    assert "workflow_start" in types, f"no workflow_start emitted; got {types}"
    assert "workflow_complete" in types, f"no workflow_complete emitted; got {types}"

    start = next(m for m in captured if m["type"] == "workflow_start")
    # C9(a): must carry workflow/index/total (not just total) so the client's
    # 20 + (index/total)*70 progress math is a real number, not NaN.
    assert set(start) >= {"type", "workflow", "index", "total"}
    assert start["index"] == 0
    assert start["total"] == 1
    assert isinstance(start["workflow"], str) and start["workflow"]

    complete = next(m for m in captured if m["type"] == "workflow_complete")
    # C9(b): the previously-dead client case now receives a message.
    assert set(complete) >= {"type", "workflow", "index", "total"}
    assert complete["index"] == 1
    assert complete["total"] == 1

    # Ordering: start → complete → terminal 'completed' (complete must precede
    # the terminal message, which resolves the client promise / tears down WS).
    assert types.index("workflow_start") < types.index("workflow_complete")
    assert types.index("workflow_complete") < types.index("completed")


def test_workflow_complete_not_emitted_on_failure(ws_env, monkeypatch):
    """A failed run reports via the 'error' message — it must NOT claim
    workflow_complete (which the frontend treats as a successful finish)."""
    captured = ws_env

    def _fake_exec_fail(*_args, **_kwargs):
        # Errors + zero stats → classify_workflow_status → 'failed'.
        return {
            "workflow_errors": [{"error": "boom"}],
            "stats": [],
            "model_stats": [],
            "outputs": [],
            "coefficients": [],
            "metadata": {},
        }

    monkeypatch.setattr(workflow_mod, "execute_workflow_sync", _fake_exec_fail)

    wf = _single_workflow_config()
    job_id = "job-c9-fail"
    _seed_job(job_id, wf)
    try:
        _run(workflow_mod._execute_workflow(job_id, wf, pool=None))
    finally:
        workflow_mod._jobs.pop(job_id, None)

    types = [m["type"] for m in captured]
    assert "workflow_start" in types
    assert (
        "workflow_complete" not in types
    ), f"workflow_complete must not fire on a failed run; got {types}"
    assert "error" in types


# ---------------------------------------------------------------------------
# Signals payloads (frontend api/signals.ts). The signals request models are
# separate from WorkflowConfig; every key the UI sends must survive validation.
# ---------------------------------------------------------------------------
SIGNALS_PAYLOADS = {
    "DatasetRequest": {
        "fundamentals_file_id": "f1",
        "forwards_file_id": "f2",
        "settlements_file_id": "f3",
        "target": "spread",
        "drivers": ["a", "b"],
        "product_type": "spread",
    },
    "RunRequest": {
        "dataset_id": "d1",
        "forecast_dates": ["2025-01-01"],
        "n_forecast_dates": 24,
        "model": "linear_reg",
    },
    "BacktestRequest": {
        "dataset_id": "d1",
        "forecast_dates": ["2025-01-01"],
        "n_forecast_dates": 24,
        "model": "linear_reg",
        "n_folds": 3,
    },
}


@pytest.mark.parametrize("model_name", sorted(SIGNALS_PAYLOADS))
def test_signals_payload_keys_survive_validation(model_name):
    import api.routes.signals as signals_mod

    payload = SIGNALS_PAYLOADS[model_name]
    dumped = getattr(signals_mod, model_name)(**payload).model_dump()
    assert set(dumped) == set(payload)
