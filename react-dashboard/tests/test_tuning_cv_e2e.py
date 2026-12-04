"""
Comprehensive tests for the React dashboard hyperparameter tuning and
cross-validation end-to-end flow.

Test structure
--------------
1. Unit tests for backend helper functions (no HTTP calls):
   - _extract_param_info()
   - _build_tune_grid()
   - _TuneResultsCollection.collect_metrics()
   - _convert_model_stats_to_stats()
   - getStatValue() aggregation logic (documented behaviour)

2. E2E integration tests (the real FastAPI app through an in-process
   ``TestClient``; no external server, and a failed run fails the tests):
   - Full workflow submission with tune_grid + vfold_cv
   - Polling until completion
   - Verifying tune_landscape shape and content
   - Verifying CV metric rows (split="cv") in stats and model_stats
   - Verifying the /tune_landscape endpoint returns available=True with params

Run:
    cd react-dashboard && python -m pytest tests/test_tuning_cv_e2e.py -v
"""

import io
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path setup so we can import backend modules directly
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

# ---------------------------------------------------------------------------
# Shared synthetic dataset factory
# ---------------------------------------------------------------------------


def make_synthetic_dataset(n: int = 80) -> pd.DataFrame:
    """Return a small regression dataset with a date column and 4 predictors.

    Kept intentionally tiny (default 80 rows) so that E2E tuning runs in
    under 5 minutes even on a slow CI machine.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=n, freq="W")
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(1, 10, n)
    x3 = rng.normal(5, 2, n)
    x4 = rng.uniform(0, 1, n)
    noise = rng.normal(0, 0.5, n)
    target = 2.5 * x1 + 0.8 * x2 - 1.2 * x3 + 3.0 * x4 + noise

    return pd.DataFrame(
        {
            "date": dates,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "target": target,
        }
    )


# ---------------------------------------------------------------------------
# Helpers to build workflow config dicts
# ---------------------------------------------------------------------------


def _base_workflow_config(
    file_id: str,
    tuning_method: str = "tune_grid",
    grid_levels: int = 3,
    cv_folds: int = 3,
) -> Dict[str, Any]:
    """Return a minimal but valid workflow config dict.

    Uses linear_reg with a tunable penalty parameter and boost_tree with
    a tunable trees parameter.  The CV type is vfold_cv so the test does
    not require chronological ordering guarantees.
    """
    return {
        "data_file_id": file_id,
        "column_roles": {
            "target": "target",
            "predictors": ["x1", "x2", "x3", "x4"],
            "date": "date",
        },
        "split_config": {"prop": 0.8},
        "recipes": [
            {
                "name": "default_recipe",
                "formula": "target ~ x1 + x2 + x3 + x4",
                "steps": [],
            }
        ],
        "models": [
            {
                "name": "Linear Regression",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {
                        "type": "tune",
                        "range": [0.001, 1.0],
                        "scale": "log",
                    }
                },
            },
            {
                "name": "Boosted Tree",
                "model_type": "boost_tree",
                "engine": "xgboost",
                "params": {
                    "trees": {
                        "type": "tune",
                        "range": [50, 200],
                        "scale": "linear",
                    }
                },
            },
        ],
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "standard",
        },
        "tuning": {
            "method": tuning_method,
            "grid_levels": grid_levels,
        },
        "cv": {
            "type": "vfold_cv",
            "v": cv_folds,
        },
        "metrics": {
            "primary": "rmse",
            "all": ["rmse", "mae", "r_squared"],
        },
        "execution": {
            "n_jobs": 1,
            "random_seed": 42,
            "save_intermediate": False,
            "generate_shap": False,
            "conformal_intervals": False,
        },
    }


# ===========================================================================
# UNIT TESTS — no HTTP calls required
# ===========================================================================


class TestExtractParamInfo:
    """Tests for WorkflowExecutor._extract_param_info()."""

    def _make_executor(self, config: Dict[str, Any]):
        """Instantiate a WorkflowExecutor with a minimal mocked data path."""
        from services.workflow_executor import WorkflowExecutor

        df = make_synthetic_dataset()
        with patch.object(WorkflowExecutor, "_load_data", return_value=df):
            executor = WorkflowExecutor(
                data_path="/fake/path.csv",
                config=config,
                results_dir=Path("/tmp"),
            )
        return executor

    def test_tune_param_extracted(self):
        """A parameter with type='tune' must appear in param_info."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}
                },
            }
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)

        assert "penalty" in info, "tune param 'penalty' must be in param_info"
        assert info["penalty"]["range"] == (
            0.001,
            1.0,
        ), "range should be stored as a tuple of floats"
        assert info["penalty"].get("trans") == "log", "log scale should set trans='log'"

    def test_fixed_param_not_extracted(self):
        """A parameter with type='fixed' must not appear in param_info."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "fixed", "value": 0.1},
                    "mixture": {"type": "tune", "range": [0.0, 1.0]},
                },
            }
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)

        assert "penalty" not in info, "fixed params must not appear in param_info"
        assert "mixture" in info, "tune param 'mixture' must appear in param_info"

    def test_integer_params_get_type_int(self):
        """Parameters in INT_PARAMS must have type='int' in their spec."""
        models_config = [
            {
                "model_type": "boost_tree",
                "engine": "xgboost",
                "params": {
                    "trees": {"type": "tune", "range": [50, 500], "scale": "linear"}
                },
            }
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)

        assert "trees" in info, "'trees' must appear in param_info"
        assert info["trees"].get("type") == "int", "'trees' must be marked as integer"

    def test_empty_params(self):
        """Models with no params produce an empty param_info dict."""
        models_config = [
            {"model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)

        assert info == {}, "empty params should yield empty param_info"

    def test_multi_model_union(self):
        """Tune params from multiple model configs are merged into one dict."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}
                },
            },
            {
                "model_type": "boost_tree",
                "engine": "xgboost",
                "params": {
                    "trees": {"type": "tune", "range": [50, 200], "scale": "linear"}
                },
            },
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)

        assert "penalty" in info
        assert "trees" in info

    def test_linear_scale_no_trans_key(self):
        """A linear-scale tune param must not set 'trans' in its spec."""
        models_config = [
            {
                "model_type": "boost_tree",
                "engine": "xgboost",
                "params": {
                    "trees": {"type": "tune", "range": [50, 500], "scale": "linear"}
                },
            }
        ]
        executor = self._make_executor(
            {"column_roles": {"target": "target"}, "models": models_config}
        )
        info = executor._extract_param_info(models_config)
        assert "trans" not in info.get("trees", {}), (
            "linear scale must not add trans key"
        )


class TestBuildTuneGrid:
    """Tests for WorkflowExecutor._build_tune_grid()."""

    def _make_executor(self, models_config: List[Dict[str, Any]]):
        from services.workflow_executor import WorkflowExecutor

        df = make_synthetic_dataset()
        with patch.object(WorkflowExecutor, "_load_data", return_value=df):
            executor = WorkflowExecutor(
                data_path="/fake/path.csv",
                config={"column_roles": {"target": "target"}, "models": models_config},
                results_dir=Path("/tmp"),
            )
        return executor

    def test_returns_dataframe_with_tune_params(self):
        """Grid must be a DataFrame with one column per tune param plus .config."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}
                },
            }
        ]
        executor = self._make_executor(models_config)
        grid = executor._build_tune_grid(models_config, grid_levels=3)

        assert grid is not None, "_build_tune_grid must return a DataFrame, not None"
        assert isinstance(grid, pd.DataFrame), "result must be a pandas DataFrame"
        assert ".config" in grid.columns, "grid must have a .config column"
        assert "penalty" in grid.columns, "grid must have a 'penalty' column"

    def test_grid_levels_controls_row_count(self):
        """For a single continuous parameter, row count equals grid_levels."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}
                },
            }
        ]
        executor = self._make_executor(models_config)

        grid_3 = executor._build_tune_grid(models_config, grid_levels=3)
        grid_5 = executor._build_tune_grid(models_config, grid_levels=5)

        assert len(grid_3) == 3, "grid_levels=3 should produce 3 rows"
        assert len(grid_5) == 5, "grid_levels=5 should produce 5 rows"

    def test_returns_none_when_no_tune_params(self):
        """Returns None when no model has a tune parameter."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {"penalty": {"type": "fixed", "value": 0.1}},
            }
        ]
        executor = self._make_executor(models_config)
        grid = executor._build_tune_grid(models_config, grid_levels=3)

        assert grid is None, "no tune params => None"

    def test_config_column_unique(self):
        """Every row in the grid must have a unique .config value."""
        models_config = [
            {
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {
                    "penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}
                },
            }
        ]
        executor = self._make_executor(models_config)
        grid = executor._build_tune_grid(models_config, grid_levels=4)

        assert grid[".config"].nunique() == len(grid), ".config values must be unique"


class TestTuneResultsCollection:
    """Tests for the _TuneResultsCollection helper class."""

    def _make_tune_result(
        self,
        wflow_id: str,
        param_name: str,
        param_values: List[float],
        metric_name: str = "rmse",
    ):
        """Build a minimal mock TuneResults object.

        The mock has:
          - .grid: DataFrame with .config + param_name columns
          - .collect_metrics(): DataFrame with .config, metric, value columns
        """
        n_configs = len(param_values)
        configs = [f"Config{i+1}" for i in range(n_configs)]

        grid = pd.DataFrame(
            {".config": configs, param_name: param_values}
        )

        # Each config evaluated on 3 folds
        rows = []
        rng = np.random.default_rng(0)
        for cfg in configs:
            for fold in range(3):
                rows.append(
                    {
                        ".config": cfg,
                        ".resample": f"Fold{fold+1}",
                        "metric": metric_name,
                        "value": rng.uniform(0.5, 2.0),
                    }
                )
        metrics_df = pd.DataFrame(rows)

        tr = MagicMock()
        tr.grid = grid
        tr.collect_metrics = MagicMock(return_value=metrics_df)
        tr._wflow_id = wflow_id
        return tr

    def test_collect_metrics_returns_all_configs(self):
        """collect_metrics(summarize=True) must return rows for ALL configs, not just best."""
        from services.workflow_executor import _TuneResultsCollection

        tr1 = self._make_tune_result("wf_linear", "penalty", [0.001, 0.01, 0.1])
        collection = _TuneResultsCollection([tr1])

        result = collection.collect_metrics(summarize=True)
        assert isinstance(result, pd.DataFrame), "result must be a DataFrame"
        # 3 configs x 1 metric = 3 rows after summarize
        assert len(result) == 3, (
            f"Expected 3 config rows (one per penalty value), got {len(result)}"
        )

    def test_collect_metrics_includes_wflow_id(self):
        """Each row must carry the wflow_id from the source TuneResults."""
        from services.workflow_executor import _TuneResultsCollection

        tr1 = self._make_tune_result("wf_lm", "penalty", [0.01, 0.1])
        collection = _TuneResultsCollection([tr1])

        result = collection.collect_metrics(summarize=True)
        assert "wflow_id" in result.columns, "wflow_id column must be present"
        assert (result["wflow_id"] == "wf_lm").all(), (
            "all rows must carry the correct wflow_id"
        )

    def test_collect_metrics_aggregates_multiple_workflows(self):
        """Multiple TuneResults objects are concatenated, not merged."""
        from services.workflow_executor import _TuneResultsCollection

        tr1 = self._make_tune_result("wf_lm", "penalty", [0.01, 0.1, 1.0])
        tr2 = self._make_tune_result("wf_bt", "trees", [50, 100, 200])
        collection = _TuneResultsCollection([tr1, tr2])

        result = collection.collect_metrics(summarize=True)
        wflow_ids = set(result["wflow_id"].tolist())
        assert "wf_lm" in wflow_ids, "wf_lm must appear in aggregated results"
        assert "wf_bt" in wflow_ids, "wf_bt must appear in aggregated results"

    def test_collect_metrics_has_mean_column(self):
        """Summarized output must contain a 'mean' column."""
        from services.workflow_executor import _TuneResultsCollection

        tr1 = self._make_tune_result("wf_lm", "penalty", [0.01, 0.1])
        collection = _TuneResultsCollection([tr1])

        result = collection.collect_metrics(summarize=True)
        assert "mean" in result.columns, "summarized output must have a 'mean' column"

    def test_collect_metrics_param_column_propagated(self):
        """After grid merge, the param column (e.g. 'penalty') must appear in output."""
        from services.workflow_executor import _TuneResultsCollection

        tr1 = self._make_tune_result("wf_lm", "penalty", [0.001, 0.01, 0.1])
        collection = _TuneResultsCollection([tr1])

        result = collection.collect_metrics(summarize=True)
        assert "penalty" in result.columns, (
            "param column 'penalty' must be merged from grid into collect_metrics output"
        )

    def test_empty_collection_returns_empty_dataframe(self):
        """An empty collection must return an empty DataFrame, not raise."""
        from services.workflow_executor import _TuneResultsCollection

        collection = _TuneResultsCollection([])
        result = collection.collect_metrics(summarize=True)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


class TestConvertModelStatsToStats:
    """Tests for results._convert_model_stats_to_stats()."""

    def _get_fn(self):
        from api.routes.results import _convert_model_stats_to_stats
        return _convert_model_stats_to_stats

    def test_is_cv_true_labels_split_as_cv(self):
        """When is_cv=True, every converted row must have split='cv'."""
        fn = self._get_fn()
        model_stats = [
            {"wflow_id": "wf1", "model": "linear_reg", "metric": "rmse", "mean": 0.5}
        ]
        result = fn(model_stats, is_cv=True)

        assert len(result) == 1
        assert result[0]["split"] == "cv", "is_cv=True must produce split='cv'"

    def test_is_cv_false_preserves_existing_split(self):
        """When is_cv=False, the original split value (or 'train') is preserved."""
        fn = self._get_fn()
        model_stats = [
            {
                "wflow_id": "wf1",
                "model": "linear_reg",
                "metric": "rmse",
                "mean": 0.5,
                "split": "test",
            }
        ]
        result = fn(model_stats, is_cv=False)

        assert result[0]["split"] == "test", (
            "is_cv=False must preserve original split value"
        )

    def test_is_cv_false_defaults_to_train(self):
        """When is_cv=False and no split field, defaults to 'train'."""
        fn = self._get_fn()
        model_stats = [
            {"wflow_id": "wf1", "model": "linear_reg", "metric": "rmse", "mean": 0.5}
        ]
        result = fn(model_stats, is_cv=False)

        assert result[0]["split"] == "train", (
            "missing split field with is_cv=False must default to 'train'"
        )

    def test_value_uses_mean_field(self):
        """The 'value' in the output row comes from the 'mean' field."""
        fn = self._get_fn()
        model_stats = [
            {"wflow_id": "wf1", "model": "m", "metric": "rmse", "mean": 1.23}
        ]
        result = fn(model_stats, is_cv=True)
        assert result[0]["value"] == 1.23

    def test_value_falls_back_to_value_field(self):
        """When 'mean' is absent, 'value' field is used as fallback."""
        fn = self._get_fn()
        model_stats = [
            {"wflow_id": "wf1", "model": "m", "metric": "rmse", "value": 2.5}
        ]
        result = fn(model_stats, is_cv=True)
        assert result[0]["value"] == 2.5

    def test_model_id_constructed_without_group(self):
        """model_id must be '{wflow_id} | {model}' and must NOT include group."""
        fn = self._get_fn()
        model_stats = [
            {
                "wflow_id": "recipe1_linear",
                "model": "linear_reg",
                "metric": "rmse",
                "mean": 0.8,
                "group": "GroupA",
            }
        ]
        result = fn(model_stats, is_cv=False)
        model_id = result[0]["model_id"]
        assert "GroupA" not in model_id, "group must NOT be embedded in model_id"
        assert "recipe1_linear" in model_id, "wflow_id must appear in model_id"

    def test_group_forwarded_as_separate_field(self):
        """Group value must appear in the 'group' field, not inside model_id."""
        fn = self._get_fn()
        model_stats = [
            {
                "wflow_id": "wf1",
                "model": "m",
                "metric": "rmse",
                "mean": 0.4,
                "group": "US",
            }
        ]
        result = fn(model_stats, is_cv=False)
        assert result[0]["group"] == "US"

    def test_empty_input_produces_empty_output(self):
        """Empty model_stats list returns empty stats list."""
        fn = self._get_fn()
        result = fn([], is_cv=True)
        assert result == []

    def test_multiple_rows_preserved(self):
        """All input rows are converted; none are dropped."""
        fn = self._get_fn()
        model_stats = [
            {"wflow_id": "wf1", "model": "m", "metric": "rmse", "mean": 0.5},
            {"wflow_id": "wf1", "model": "m", "metric": "mae", "mean": 0.3},
            {"wflow_id": "wf2", "model": "n", "metric": "rmse", "mean": 0.7},
        ]
        result = fn(model_stats, is_cv=True)
        assert len(result) == 3, "all 3 input rows must produce 3 output rows"


class TestGetStatValueLogic:
    """
    Documents and tests the logic of the frontend getStatValue() aggregation.

    getStatValue(metric, split?) works on an array of stat rows and:
    - Filters rows where row.metric === metric AND (split is undefined OR row.split === split)
    - Returns undefined when no match
    - Returns the single value when exactly one match
    - Returns the arithmetic mean when multiple rows match (multi-group scenario)

    Because this is TypeScript we test the Python-equivalent logic here using
    the same filtering approach to verify the backend produces data compatible
    with what the frontend expects.
    """

    @staticmethod
    def get_stat_value(
        stats: List[Dict[str, Any]], metric: str, split: Optional[str] = None
    ) -> Optional[float]:
        """Python reimplementation of the TypeScript getStatValue() function."""
        matches = [
            s
            for s in stats
            if s.get("metric") == metric
            and (split is None or s.get("split") == split)
            and isinstance(s.get("value"), (int, float))
        ]
        if not matches:
            return None
        if len(matches) == 1:
            return float(matches[0]["value"])
        # Multiple matches — return mean (multi-group case)
        return sum(float(m["value"]) for m in matches) / len(matches)

    def test_single_match_returns_value(self):
        stats = [{"metric": "rmse", "split": "cv", "value": 1.5}]
        result = self.get_stat_value(stats, "rmse", "cv")
        assert result == 1.5

    def test_no_match_returns_none(self):
        stats = [{"metric": "mae", "split": "cv", "value": 0.9}]
        result = self.get_stat_value(stats, "rmse", "cv")
        assert result is None

    def test_split_filter_applied(self):
        """Rows with wrong split must be excluded."""
        stats = [
            {"metric": "rmse", "split": "train", "value": 0.4},
            {"metric": "rmse", "split": "cv", "value": 1.2},
        ]
        assert self.get_stat_value(stats, "rmse", "cv") == 1.2
        assert self.get_stat_value(stats, "rmse", "train") == 0.4

    def test_no_split_filter_returns_first_match(self):
        """When split is None, all rows matching metric are considered."""
        stats = [
            {"metric": "rmse", "split": "train", "value": 0.4},
            {"metric": "rmse", "split": "cv", "value": 1.2},
        ]
        # No split filter — both match; mean is returned
        result = self.get_stat_value(stats, "rmse")
        assert result == pytest.approx(0.8, abs=1e-9)

    def test_multi_group_returns_mean(self):
        """Multiple groups with same metric+split must be averaged."""
        stats = [
            {"metric": "rmse", "split": "cv", "value": 1.0},
            {"metric": "rmse", "split": "cv", "value": 3.0},
        ]
        result = self.get_stat_value(stats, "rmse", "cv")
        assert result == pytest.approx(2.0, abs=1e-9)

    def test_cv_metric_lookup(self):
        """CV metrics (split='cv') are found when backend inserts them correctly."""
        # Simulate the backend cv_stat_rows format
        cv_stats = [
            {"metric": "rmse", "split": "cv", "value": 0.95, "wflow_id": "wf1"},
            {"metric": "mae", "split": "cv", "value": 0.72, "wflow_id": "wf1"},
        ]
        assert self.get_stat_value(cv_stats, "rmse", "cv") == pytest.approx(0.95)
        assert self.get_stat_value(cv_stats, "mae", "cv") == pytest.approx(0.72)
        assert self.get_stat_value(cv_stats, "mape", "cv") is None


# ===========================================================================
# E2E INTEGRATION TESTS — the real app, in process (no external server)
# ===========================================================================

API_BASE = "/api"
MAX_POLL_SECONDS = 300  # 5 minutes hard cap per test


@pytest.fixture(scope="module")
def e2e_client(tmp_path_factory):
    """The dashboard's own FastAPI app behind an in-process ``TestClient``.

    Uploads, results and the job store go to temporary folders. The client is
    entered as a context manager so the app's event loop stays alive between
    requests: ``/api/workflow/run`` starts the run as a background task on
    that loop and the tests poll it exactly as the frontend does.
    """
    from fastapi.testclient import TestClient

    import api.routes.data as data_routes
    import api.routes.workflow as workflow_routes
    from config import settings
    from main import app

    patcher = pytest.MonkeyPatch()
    uploads = tmp_path_factory.mktemp("tuning_cv_e2e_uploads")
    results = tmp_path_factory.mktemp("tuning_cv_e2e_results")
    patcher.setattr(settings, "UPLOAD_DIR", uploads)
    patcher.setattr(settings, "RESULTS_DIR", results)
    patcher.setattr(workflow_routes, "_JOBS_FILE", results / "_jobs.json")
    cached_before = set(data_routes._data_cache)
    jobs_before = set(workflow_routes._jobs)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        for key in set(data_routes._data_cache) - cached_before:
            data_routes._data_cache.pop(key, None)
        for key in set(workflow_routes._jobs) - jobs_before:
            workflow_routes._jobs.pop(key, None)
        patcher.undo()


def _upload_dataset(client, df: pd.DataFrame) -> str:
    """Upload a DataFrame as CSV and return the file_id."""
    csv_buf = io.BytesIO(df.to_csv(index=False).encode())
    filename = f"test_data_{uuid.uuid4().hex[:8]}.csv"
    resp = client.post(
        f"{API_BASE}/data/upload",
        files={"file": (filename, csv_buf, "text/csv")},
    )
    assert resp.status_code == 200, (
        f"Upload failed ({resp.status_code}): {resp.text[:300]}"
    )
    return resp.json()["file_id"]


def _submit_workflow(client, config: Dict[str, Any]) -> str:
    """Submit a workflow run and return the job_id."""
    resp = client.post(f"{API_BASE}/workflow/run", json=config)
    assert resp.status_code == 200, (
        f"Workflow submission failed ({resp.status_code}): {resp.text[:400]}"
    )
    return resp.json()["job_id"]


def _poll_until_complete(
    client, job_id: str, timeout: int = MAX_POLL_SECONDS
) -> Dict[str, Any]:
    """Poll status until complete/failed, then return the status dict."""
    deadline = time.time() + timeout
    sleep_interval = 0.5

    while time.time() < deadline:
        resp = client.get(f"{API_BASE}/workflow/status/{job_id}")
        assert resp.status_code == 200, f"Status check failed: {resp.text[:300]}"
        status = resp.json()

        if status["status"] in ("completed", "failed", "cancelled"):
            return status

        time.sleep(sleep_interval)
        sleep_interval = min(sleep_interval * 1.2, 5.0)

    pytest.fail(
        f"Job {job_id} did not complete within {timeout} seconds. "
        "Increase MAX_POLL_SECONDS or check backend logs."
    )


def _get_results(client, job_id: str) -> Dict[str, Any]:
    """Fetch the full results JSON for a completed job."""
    resp = client.get(f"{API_BASE}/results/{job_id}")
    assert resp.status_code == 200, (
        f"Results fetch failed ({resp.status_code}): {resp.text[:300]}"
    )
    return resp.json()


def _get_tune_landscape(client, job_id: str) -> Dict[str, Any]:
    """Fetch the tune_landscape for a job."""
    resp = client.get(f"{API_BASE}/results/{job_id}/tune_landscape")
    assert resp.status_code == 200, (
        f"tune_landscape fetch failed ({resp.status_code}): {resp.text[:300]}"
    )
    return resp.json()


# ---------------------------------------------------------------------------
# Fixture: run the tuning workflow once and share results across E2E tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tuning_e2e_results(e2e_client):
    """
    Module-scoped fixture that:
    1. Uploads a synthetic dataset
    2. Submits a tune_grid workflow (2 models, 3 folds, 3 grid levels)
    3. Polls to completion
    4. Returns (results_dict, tune_landscape_dict, job_id)

    A run that does not complete fails every test that uses it.
    """
    df = make_synthetic_dataset(n=80)
    file_id = _upload_dataset(e2e_client, df)

    config = _base_workflow_config(
        file_id=file_id,
        tuning_method="tune_grid",
        grid_levels=3,
        cv_folds=3,
    )

    job_id = _submit_workflow(e2e_client, config)
    status = _poll_until_complete(e2e_client, job_id)

    assert status["status"] == "completed", (
        f"Workflow failed. Error: {status.get('error')}. "
        "Check backend logs for details."
    )

    results = _get_results(e2e_client, job_id)
    tune_landscape = _get_tune_landscape(e2e_client, job_id)

    return results, tune_landscape, job_id


# ---------------------------------------------------------------------------
# E2E: tune_landscape assertions
# ---------------------------------------------------------------------------


class TestE2ETuneLandscape:
    """Verify the tune_landscape produced by a tune_grid workflow."""

    def test_tune_landscape_available(self, tuning_e2e_results):
        """The tune_landscape endpoint must report available=True."""
        _, landscape, _ = tuning_e2e_results
        assert landscape.get("available") is True, (
            "tune_landscape.available must be True after a tuning run. "
            f"Full response: {landscape}"
        )

    def test_combinations_not_empty(self, tuning_e2e_results):
        """combinations list must be non-empty."""
        _, landscape, _ = tuning_e2e_results
        combinations = landscape.get("combinations", [])
        assert len(combinations) > 0, (
            "tune_landscape.combinations must not be empty after tune_grid"
        )

    def test_combinations_have_non_empty_params(self, tuning_e2e_results):
        """At least one combination must have a non-empty params dict."""
        _, landscape, _ = tuning_e2e_results
        combinations = landscape.get("combinations", [])
        combos_with_params = [c for c in combinations if c.get("params")]
        assert len(combos_with_params) > 0, (
            "At least one combination must carry actual hyperparameter values "
            f"in its params dict. Got combinations: {combinations[:3]}"
        )

    def test_combination_params_contain_expected_keys(self, tuning_e2e_results):
        """Each combination with params must contain 'penalty' or 'trees'."""
        _, landscape, _ = tuning_e2e_results
        combinations = landscape.get("combinations", [])
        for combo in combinations:
            params = combo.get("params", {})
            if params:
                param_keys = set(params.keys())
                assert param_keys & {"penalty", "trees"}, (
                    f"Combination params {params} do not contain known tune keys "
                    "(expected 'penalty' or 'trees')"
                )

    def test_combination_mean_is_finite_float(self, tuning_e2e_results):
        """Every combination must have a finite numeric mean."""
        _, landscape, _ = tuning_e2e_results
        for combo in landscape.get("combinations", []):
            mean = combo.get("mean")
            assert isinstance(mean, (int, float)), (
                f"combination mean must be numeric, got {type(mean)}: {combo}"
            )
            assert not (isinstance(mean, float) and (mean != mean or abs(mean) == float("inf"))), (
                f"combination mean must be finite, got {mean}"
            )

    def test_combination_metric_field_present(self, tuning_e2e_results):
        """Every combination must carry a metric name string."""
        _, landscape, _ = tuning_e2e_results
        for combo in landscape.get("combinations", []):
            assert isinstance(combo.get("metric"), str) and combo["metric"], (
                f"combination metric must be a non-empty string: {combo}"
            )

    def test_best_params_present(self, tuning_e2e_results):
        """best_params must be a non-None dict."""
        _, landscape, _ = tuning_e2e_results
        best = landscape.get("best_params")
        assert best is not None and isinstance(best, dict), (
            "best_params must be a non-None dict after tuning"
        )

    def test_wflow_id_present_in_combinations(self, tuning_e2e_results):
        """Combinations should carry a wflow_id to identify the workflow."""
        _, landscape, _ = tuning_e2e_results
        combos_with_wflow = [
            c for c in landscape.get("combinations", []) if c.get("wflow_id")
        ]
        assert len(combos_with_wflow) > 0, (
            "At least some combinations must carry a wflow_id"
        )

    def test_expected_combination_count(self, tuning_e2e_results):
        """
        With 2 models and grid_levels=3, expect at least 3 combinations per metric
        per workflow.  The exact count depends on grid structure but must be >= 3.
        """
        _, landscape, _ = tuning_e2e_results
        combinations = landscape.get("combinations", [])
        # 2 models x 3 grid levels x 1+ metrics = at least 6 combinations
        assert len(combinations) >= 3, (
            f"Expected >= 3 combinations, got {len(combinations)}"
        )


# ---------------------------------------------------------------------------
# E2E: stats and model_stats CV metric assertions
# ---------------------------------------------------------------------------


class TestE2ECVMetricsInStats:
    """Verify CV metric rows (split='cv') are present in the result JSON."""

    def test_stats_contains_cv_split_entries(self, tuning_e2e_results):
        """result['stats'] must contain at least one row with split='cv'."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        cv_rows = [s for s in stats if s.get("split") == "cv"]
        assert len(cv_rows) > 0, (
            "stats must contain rows with split='cv' after running tune_grid with CV. "
            f"Found splits: {list({s.get('split') for s in stats})}"
        )

    def test_model_stats_contains_cv_split_entries(self, tuning_e2e_results):
        """result['model_stats'] must contain at least one row with split='cv'."""
        results, _, _ = tuning_e2e_results
        model_stats = results.get("model_stats", [])
        cv_rows = [s for s in model_stats if s.get("split") == "cv"]
        assert len(cv_rows) > 0, (
            "model_stats must contain rows with split='cv' after tune_grid+CV. "
            f"Found splits: {list({s.get('split') for s in model_stats})}"
        )

    def test_cv_metrics_include_rmse(self, tuning_e2e_results):
        """CV rows must include the rmse metric (requested in config)."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        cv_rmse_rows = [
            s for s in stats if s.get("split") == "cv" and s.get("metric") == "rmse"
        ]
        assert len(cv_rmse_rows) > 0, (
            "Expected at least one stats row with split='cv' and metric='rmse'. "
            f"CV rows present: {[s for s in stats if s.get('split') == 'cv'][:5]}"
        )

    def test_cv_metrics_include_mae(self, tuning_e2e_results):
        """CV rows must include the mae metric (requested in config)."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        cv_mae_rows = [
            s for s in stats if s.get("split") == "cv" and s.get("metric") == "mae"
        ]
        assert len(cv_mae_rows) > 0, (
            "Expected at least one stats row with split='cv' and metric='mae'."
        )

    def test_cv_metric_values_are_finite(self, tuning_e2e_results):
        """All CV metric values must be finite numbers."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        cv_rows = [s for s in stats if s.get("split") == "cv"]
        for row in cv_rows:
            val = row.get("value")
            assert val is not None, f"CV stat row has None value: {row}"
            assert isinstance(val, (int, float)), (
                f"CV stat value must be numeric, got {type(val)}: {row}"
            )
            assert not (
                isinstance(val, float) and (val != val or abs(val) == float("inf"))
            ), f"CV stat value must be finite: {row}"

    def test_cv_metric_wflow_id_present(self, tuning_e2e_results):
        """Every CV stats row must carry a wflow_id."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        cv_rows = [s for s in stats if s.get("split") == "cv"]
        for row in cv_rows:
            assert row.get("wflow_id"), (
                f"CV stat row missing wflow_id: {row}"
            )


# ---------------------------------------------------------------------------
# E2E: /results/{job_id} endpoint structural assertions
# ---------------------------------------------------------------------------


class TestE2EResultsEndpoint:
    """Verify the structure of the /results/{job_id} endpoint response."""

    def test_results_has_tune_landscape_key(self, tuning_e2e_results):
        """The raw results JSON must contain a 'tune_landscape' key after tuning."""
        results, _, _ = tuning_e2e_results
        assert "tune_landscape" in results, (
            "results JSON must have a 'tune_landscape' key after tune_grid"
        )

    def test_results_tune_landscape_has_combinations(self, tuning_e2e_results):
        """The embedded tune_landscape must have a combinations list."""
        results, _, _ = tuning_e2e_results
        tl = results.get("tune_landscape") or {}
        assert isinstance(tl.get("combinations"), list), (
            "tune_landscape.combinations must be a list"
        )

    def test_results_has_stats(self, tuning_e2e_results):
        """Results must contain a non-empty stats list."""
        results, _, _ = tuning_e2e_results
        stats = results.get("stats", [])
        assert isinstance(stats, list) and len(stats) > 0, (
            "stats must be a non-empty list"
        )

    def test_results_has_model_stats(self, tuning_e2e_results):
        """Results must contain a non-empty model_stats list."""
        results, _, _ = tuning_e2e_results
        model_stats = results.get("model_stats", [])
        assert isinstance(model_stats, list) and len(model_stats) > 0, (
            "model_stats must be a non-empty list"
        )

    def test_results_has_outputs(self, tuning_e2e_results):
        """Results must contain an outputs list (train + test predictions)."""
        results, _, _ = tuning_e2e_results
        outputs = results.get("outputs", [])
        assert isinstance(outputs, list) and len(outputs) > 0, (
            "outputs must be a non-empty list"
        )

    def test_results_metadata_records_tuning_method(self, tuning_e2e_results):
        """metadata.tuning_method must reflect the method used (tune_grid)."""
        results, _, _ = tuning_e2e_results
        metadata = results.get("metadata", {})
        assert metadata.get("tuning_method") in ("tune_grid", "grid"), (
            f"metadata.tuning_method must be 'tune_grid' or 'grid', "
            f"got '{metadata.get('tuning_method')}'"
        )

    def test_results_workflow_errors_is_list(self, tuning_e2e_results):
        """workflow_errors must be a list (may be empty on success)."""
        results, _, _ = tuning_e2e_results
        errors = results.get("workflow_errors", [])
        assert isinstance(errors, list), "workflow_errors must be a list"


# ---------------------------------------------------------------------------
# E2E: /results/{job_id}/tune_landscape endpoint via separate HTTP call
# ---------------------------------------------------------------------------


class TestE2ETuneLandscapeEndpoint:
    """Verify the dedicated /tune_landscape endpoint."""

    def test_endpoint_returns_available_true(self, tuning_e2e_results):
        _, landscape, job_id = tuning_e2e_results
        assert landscape.get("available") is True

    def test_endpoint_combinations_have_params(self, tuning_e2e_results):
        _, landscape, _ = tuning_e2e_results
        combos = [
            c for c in landscape.get("combinations", []) if c.get("params")
        ]
        assert len(combos) > 0, (
            "At least one combination returned by the endpoint must have non-empty params"
        )

    def test_endpoint_combinations_have_numeric_mean(self, tuning_e2e_results):
        _, landscape, _ = tuning_e2e_results
        for combo in landscape.get("combinations", []):
            mean = combo.get("mean")
            assert isinstance(mean, (int, float)) and mean == mean, (
                f"Combination mean must be a finite number, got: {mean}"
            )

    def test_endpoint_combinations_have_metric_string(self, tuning_e2e_results):
        _, landscape, _ = tuning_e2e_results
        for combo in landscape.get("combinations", []):
            metric = combo.get("metric")
            assert isinstance(metric, str) and metric, (
                f"Each combination must have a non-empty metric string: {combo}"
            )


# ---------------------------------------------------------------------------
# E2E: fit_resamples path (no tuning params, CV only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cv_only_e2e_results(e2e_client):
    """
    Run a workflow with fit_resamples (no tune params) to verify that CV
    metrics still appear in stats with split='cv'.

    A run that does not complete fails every test that uses it.
    """
    df = make_synthetic_dataset(n=80)
    file_id = _upload_dataset(e2e_client, df)

    config = _base_workflow_config(
        file_id=file_id,
        tuning_method="fit_resamples",
        grid_levels=3,
        cv_folds=3,
    )
    # Override models to have no tune params
    config["models"] = [
        {
            "name": "Linear Regression",
            "model_type": "linear_reg",
            "engine": "sklearn",
            "params": {"penalty": {"type": "fixed", "value": 0.1}},
        }
    ]

    job_id = _submit_workflow(e2e_client, config)
    status = _poll_until_complete(e2e_client, job_id)

    assert status["status"] == "completed", (
        f"fit_resamples workflow did not complete (status={status['status']}). "
        f"Error: {status.get('error')}"
    )

    results = _get_results(e2e_client, job_id)
    return results, job_id


class TestE2ECVOnly:
    """Verify CV metrics for a plain fit_resamples run (no hyperparameter tuning)."""

    def test_cv_stats_present_for_resamples(self, cv_only_e2e_results):
        """Even without tuning, CV stats rows with split='cv' must appear."""
        results, _ = cv_only_e2e_results
        stats = results.get("stats", [])
        cv_rows = [s for s in stats if s.get("split") == "cv"]
        assert len(cv_rows) > 0, (
            "fit_resamples should still produce split='cv' stat rows. "
            f"Splits found: {list({s.get('split') for s in stats})}"
        )

    def test_cv_rmse_present_for_resamples(self, cv_only_e2e_results):
        results, _ = cv_only_e2e_results
        stats = results.get("stats", [])
        cv_rmse = [
            s for s in stats if s.get("split") == "cv" and s.get("metric") == "rmse"
        ]
        assert len(cv_rmse) > 0, "CV rmse must appear in stats for fit_resamples run"
