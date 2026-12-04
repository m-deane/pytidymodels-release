"""Acceptance tests for GET /api/results/{job_id}/leaderboard (I9).

HONESTY HOLD: the leaderboard endpoint ranks models by REAL backend-sourced
metrics and attaches GENUINE per-fold CV sparkline trajectories. When no
fold-level CV data exists for a row, ``cvTrajectory`` MUST stay ``None`` and
``cvTrajectoryStatus`` MUST be the explicit string ``"pending"`` — the endpoint
is NEVER allowed to average, interpolate, or otherwise fabricate a trajectory.

These tests run against a temporary RESULTS_DIR so they never touch the real
results store, and they clear the module-level results cache so each GET reads
the freshly written file from disk.
"""

import json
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
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()

    from main import app

    yield TestClient(app)

    results_mod._results_cache.clear()


def _write_result(results_dir: Path, job_id: str, payload: dict) -> None:
    with open(results_dir / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


def _two_model_result_with_folds() -> dict:
    """Two models, both with real test stats; only model A has per-fold CV data."""
    return {
        "outputs": [],
        "coefficients": [],
        "stats": [
            # Model A — test RMSE 0.50 (better)
            {
                "metric": "rmse",
                "value": 0.50,
                "split": "test",
                "model": "linear_reg",
                "wflow_id": "wfA",
                "model_id": "wfA | linear_reg",
            },
            {
                "metric": "rsq",
                "value": 0.91,
                "split": "test",
                "model": "linear_reg",
                "wflow_id": "wfA",
                "model_id": "wfA | linear_reg",
            },
            # Model B — test RMSE 1.20 (worse)
            {
                "metric": "rmse",
                "value": 1.20,
                "split": "test",
                "model": "rand_forest",
                "wflow_id": "wfB",
                "model_id": "wfB | rand_forest",
            },
        ],
        "model_stats": [],
        # GENUINE per-fold CV series — only for model A.
        "cv_fold_metrics": [
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "metric": "rmse",
                "fold": "Fold01",
                "value": 0.62,
            },
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "metric": "rmse",
                "fold": "Fold02",
                "value": 0.55,
            },
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "metric": "rmse",
                "fold": "Fold03",
                "value": 0.48,
            },
        ],
        "metadata": {"tuning_method": "fit_resamples"},
    }


def test_leaderboard_ranks_on_primary_metric(client, tmp_path):
    """Rows are ranked server-side on the primary metric (lower RMSE = rank 1)."""
    _write_result(tmp_path / "results", "job1", _two_model_result_with_folds())

    resp = client.get("/api/results/job1/leaderboard")
    assert resp.status_code == 200
    body = resp.json()

    assert body["primary_metric"] == "test_rmse"
    rows = body["rows"]
    assert len(rows) == 2

    # Model A (rmse 0.50) ranks ahead of Model B (rmse 1.20).
    assert rows[0]["model_id"] == "wfA | linear_reg"
    assert rows[0]["rank"] == 1
    assert rows[0]["primaryValue"] == pytest.approx(0.50)
    assert rows[1]["model_id"] == "wfB | rand_forest"
    assert rows[1]["rank"] == 2
    assert rows[1]["primaryValue"] == pytest.approx(1.20)


def test_real_trajectory_is_exact_per_fold_series(client, tmp_path):
    """A non-null cvTrajectory is the EXACT persisted per-fold series, in order.

    This is the anti-fabrication assertion: every value must equal a real stored
    fold value and the length must equal the number of folds. No averaging, no
    interpolation, no synthetic points.
    """
    _write_result(tmp_path / "results", "job2", _two_model_result_with_folds())

    resp = client.get("/api/results/job2/leaderboard")
    assert resp.status_code == 200
    rows = resp.json()["rows"]

    row_a = next(r for r in rows if r["model_id"] == "wfA | linear_reg")
    assert row_a["cvTrajectoryStatus"] == "per_fold"
    assert row_a["cvTrajectoryMetric"] == "rmse"
    # Exact stored values, ordered Fold01, Fold02, Fold03 — NOT averaged.
    assert row_a["cvTrajectory"] == pytest.approx([0.62, 0.55, 0.48])
    # Length matches fold count from the source data (anti-interpolation guard).
    assert len(row_a["cvTrajectory"]) == 3
    # Every trajectory value is one of the genuine stored fold values.
    stored = {0.62, 0.55, 0.48}
    for v in row_a["cvTrajectory"]:
        assert any(abs(v - s) < 1e-9 for s in stored)


def test_missing_fold_data_is_honest_pending(client, tmp_path):
    """A model with NO per-fold series gets cvTrajectory=None + status 'pending'."""
    _write_result(tmp_path / "results", "job3", _two_model_result_with_folds())

    resp = client.get("/api/results/job3/leaderboard")
    rows = resp.json()["rows"]

    row_b = next(r for r in rows if r["model_id"] == "wfB | rand_forest")
    assert row_b["cvTrajectory"] is None
    assert row_b["cvTrajectoryStatus"] == "pending"
    assert row_b["cvTrajectoryMetric"] is None


def test_single_fit_not_double_counted_metadata_vs_global(client, tmp_path):
    """U3/M8: a single ungrouped fit must produce ONE leaderboard row.

    The executor tags performance metrics with group='global' but model-level
    metadata (hyperparam_*, engine, an all-None junk row) with group=None.
    Enumerating both buckets used to emit a phantom (model_id, None) identity
    next to the real (model_id, 'global') one. The metadata-only bucket must be
    dropped, leaving exactly one row that carries the real metrics."""
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            # group=None metadata-only rows (the phantom source)
            {"metric": "hyperparam_penalty", "value": 0.1, "split": "",
             "group": None, "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
            {"metric": "engine", "value": "sklearn", "split": "",
             "group": None, "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
            {"metric": None, "value": None, "split": None,
             "group": None, "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
            # group="global" rows carrying the real metrics
            {"metric": "rmse", "value": 0.45, "split": "test",
             "group": "global", "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
            {"metric": "r_squared", "value": 0.98, "split": "test",
             "group": "global", "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
            {"metric": "engine", "value": "sklearn", "split": "",
             "group": "global", "model": "linear_reg", "wflow_id": "wf1",
             "model_id": "wf1 | linear_reg"},
        ],
        "model_stats": [],
        "metadata": {"tuning_method": "none"},
    }
    _write_result(tmp_path / "results", "job_m8", payload)

    resp = client.get("/api/results/job_m8/leaderboard")
    assert resp.status_code == 200
    rows = resp.json()["rows"]

    # Exactly one row — the metadata-only None bucket is dropped.
    assert len(rows) == 1
    row = rows[0]
    assert row["model_id"] == "wf1 | linear_reg"
    assert row["group"] == "global"
    assert row["primaryValue"] == pytest.approx(0.45)
    assert row["test_rsq"] == pytest.approx(0.98)
    assert row["engine"] == "sklearn"


def test_no_cv_fold_metrics_all_pending(client, tmp_path):
    """When cv_fold_metrics is entirely absent, every row is honestly pending."""
    payload = _two_model_result_with_folds()
    payload.pop("cv_fold_metrics")
    _write_result(tmp_path / "results", "job4", payload)

    resp = client.get("/api/results/job4/leaderboard")
    rows = resp.json()["rows"]
    assert len(rows) == 2
    assert all(r["cvTrajectory"] is None for r in rows)
    assert all(r["cvTrajectoryStatus"] == "pending" for r in rows)


def test_primary_metric_query_param_changes_rank(client, tmp_path):
    """Switching the primary metric to a 'higher is better' metric flips order."""
    _write_result(tmp_path / "results", "job5", _two_model_result_with_folds())

    # Rank on test_rsq (desc). Only model A has rsq, so it ranks 1; B has no rsq
    # value and sorts to the end with rank=None (never a fabricated rank).
    resp = client.get("/api/results/job5/leaderboard?primary_metric=test_rsq")
    assert resp.status_code == 200
    body = resp.json()
    assert body["primary_metric"] == "test_rsq"
    rows = body["rows"]

    row_a = next(r for r in rows if r["model_id"] == "wfA | linear_reg")
    row_b = next(r for r in rows if r["model_id"] == "wfB | rand_forest")
    assert row_a["rank"] == 1
    assert row_a["primaryValue"] == pytest.approx(0.91)
    assert row_b["rank"] is None
    assert row_b["primaryValue"] is None


def test_invalid_primary_metric_falls_back(client, tmp_path):
    """An unknown primary_metric falls back to test_rmse rather than erroring."""
    _write_result(tmp_path / "results", "job6", _two_model_result_with_folds())

    resp = client.get("/api/results/job6/leaderboard?primary_metric=not_a_metric")
    assert resp.status_code == 200
    assert resp.json()["primary_metric"] == "test_rmse"


def test_grouped_panel_trajectories_are_per_group(client, tmp_path):
    """Per-group panel folds resolve to the right group's series, no cross-mixing."""
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "metric": "rmse",
                "value": 0.40,
                "split": "test",
                "model": "linear_reg",
                "wflow_id": "wfA",
                "group": "north",
                "model_id": "wfA | linear_reg",
            },
            {
                "metric": "rmse",
                "value": 0.70,
                "split": "test",
                "model": "linear_reg",
                "wflow_id": "wfA",
                "group": "south",
                "model_id": "wfA | linear_reg",
            },
        ],
        "model_stats": [],
        "cv_fold_metrics": [
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "group": "north",
                "metric": "rmse",
                "fold": "0",
                "value": 0.41,
            },
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "group": "north",
                "metric": "rmse",
                "fold": "1",
                "value": 0.39,
            },
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "group": "south",
                "metric": "rmse",
                "fold": "0",
                "value": 0.72,
            },
            {
                "model_id": "wfA | linear_reg",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "group": "south",
                "metric": "rmse",
                "fold": "1",
                "value": 0.68,
            },
        ],
        "metadata": {"tuning_method": "fit_resamples"},
    }
    _write_result(tmp_path / "results", "job7", payload)

    resp = client.get("/api/results/job7/leaderboard")
    rows = resp.json()["rows"]
    by_group = {r["group"]: r for r in rows}

    assert by_group["north"]["cvTrajectory"] == pytest.approx([0.41, 0.39])
    assert by_group["south"]["cvTrajectory"] == pytest.approx([0.72, 0.68])
    # No cross-group contamination: north never contains south's values.
    assert 0.72 not in by_group["north"]["cvTrajectory"]


def test_multi_config_trajectory_uses_single_config(client, tmp_path):
    """When tuning produced multiple configs, the series is one real config only.

    Mixing folds across configs would be a fabricated trajectory; the endpoint
    restricts to the config with the most folds.
    """
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "metric": "rmse",
                "value": 0.50,
                "split": "cv",
                "model": "boost_tree",
                "wflow_id": "wfT",
                "model_id": "wfT | boost_tree",
            },
        ],
        "model_stats": [],
        "cv_fold_metrics": [
            # Config 1 — 3 folds (the winning, most-populated config)
            {
                "model_id": "wfT | boost_tree",
                "wflow_id": "wfT",
                "model": "boost_tree",
                "metric": "rmse",
                "fold": "Fold01",
                "value": 0.51,
                "config": "Config01",
            },
            {
                "model_id": "wfT | boost_tree",
                "wflow_id": "wfT",
                "model": "boost_tree",
                "metric": "rmse",
                "fold": "Fold02",
                "value": 0.49,
                "config": "Config01",
            },
            {
                "model_id": "wfT | boost_tree",
                "wflow_id": "wfT",
                "model": "boost_tree",
                "metric": "rmse",
                "fold": "Fold03",
                "value": 0.50,
                "config": "Config01",
            },
            # Config 2 — 2 folds (should be excluded from the series)
            {
                "model_id": "wfT | boost_tree",
                "wflow_id": "wfT",
                "model": "boost_tree",
                "metric": "rmse",
                "fold": "Fold01",
                "value": 0.90,
                "config": "Config02",
            },
            {
                "model_id": "wfT | boost_tree",
                "wflow_id": "wfT",
                "model": "boost_tree",
                "metric": "rmse",
                "fold": "Fold02",
                "value": 0.88,
                "config": "Config02",
            },
        ],
        "metadata": {"tuning_method": "tune_grid"},
    }
    _write_result(tmp_path / "results", "job8", payload)

    resp = client.get("/api/results/job8/leaderboard?primary_metric=cv_rmse")
    rows = resp.json()["rows"]
    row = next(r for r in rows if r["model_id"] == "wfT | boost_tree")

    # Only Config01's three folds, in order — no Config02 values mixed in.
    assert row["cvTrajectory"] == pytest.approx([0.51, 0.49, 0.50])
    assert 0.90 not in row["cvTrajectory"]
    assert 0.88 not in row["cvTrajectory"]


def test_multi_config_trajectory_uses_the_selected_config(client, tmp_path):
    """Rows flagged ``selected`` (the config the tuned model was refitted
    with) win over the "most folds, lowest id" rule used for older runs."""

    def fold(config, n, value, selected):
        return {
            "model_id": "wfT",
            "wflow_id": "wfT",
            "model": "linear_reg",
            "metric": "rmse",
            "fold": f"Slice{n:02d}",
            "value": value,
            "config": config,
            "selected": selected,
        }

    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [
            {
                "metric": "rmse",
                "value": 116.75,
                "split": "cv",
                "model": "linear_reg",
                "wflow_id": "wfT",
                "model_id": "wfT",
            },
        ],
        "model_stats": [],
        "cv_fold_metrics": [
            fold("config_001", 1, 96.87, False),
            fold("config_001", 2, 91.36, False),
            fold("config_003", 1, 96.10, True),
            fold("config_003", 2, 90.95, True),
        ],
        "metadata": {"tuning_method": "tune_grid"},
    }
    _write_result(tmp_path / "results", "job_sel", payload)

    resp = client.get("/api/results/job_sel/leaderboard?primary_metric=cv_rmse")
    row = next(r for r in resp.json()["rows"] if r["model_id"] == "wfT")
    assert row["cvTrajectory"] == pytest.approx([96.10, 90.95])
    assert row["cv_rmse"] == pytest.approx(116.75)


def test_empty_stats_returns_empty_rows(client, tmp_path):
    """No models -> empty leaderboard (never fabricated rows)."""
    _write_result(
        tmp_path / "results",
        "job9",
        {
            "outputs": [],
            "coefficients": [],
            "stats": [],
            "model_stats": [],
            "metadata": {"tuning_method": "none"},
        },
    )
    resp = client.get("/api/results/job9/leaderboard")
    assert resp.status_code == 200
    assert resp.json()["rows"] == []


def _single_series_payload(folds, stats):
    return {
        "outputs": [],
        "coefficients": [],
        "stats": stats,
        "model_stats": [],
        "cv_fold_metrics": [
            {
                "model_id": "wfA",
                "wflow_id": "wfA",
                "model": "linear_reg",
                "metric": "rmse",
                "fold": f"Slice{i + 1:02d}",
                "value": v,
            }
            for i, v in enumerate(folds)
        ],
        "metadata": {"tuning_method": "none"},
    }


def _stat(value, split, group=None):
    row = {
        "metric": "rmse",
        "value": value,
        "split": split,
        "model": "linear_reg",
        "wflow_id": "wfA",
        "model_id": "wfA",
    }
    if group is not None:
        row["group"] = group
    return row


def test_fold_series_is_shown_once_on_the_ungrouped_row(client, tmp_path):
    """A single-series fit keeps its test and CV stats ungrouped and its train
    stats under "global"; the fold rows carry no group. The series belongs to
    the ungrouped row only, so the train-only "global" row stays pending. A
    real panel group never borrows it."""
    folds = [0.81, 0.77, 0.92, 0.85]
    payload = _single_series_payload(
        folds,
        [
            _stat(0.61, "train", group="global"),
            _stat(0.88, "test"),
            _stat(0.84, "cv"),
            _stat(0.95, "test", group="north"),
        ],
    )
    _write_result(tmp_path / "results", "job10", payload)

    resp = client.get("/api/results/job10/leaderboard")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    by_group = {r["group"]: r for r in rows if r["model_id"] == "wfA"}

    assert by_group[None]["cvTrajectoryStatus"] == "per_fold"
    assert by_group[None]["cvTrajectory"] == pytest.approx(folds)
    assert by_group["global"]["cvTrajectory"] is None
    assert by_group["global"]["cvTrajectoryStatus"] == "pending"
    # A real panel group has no fold rows of its own and stays pending.
    assert by_group["north"]["cvTrajectory"] is None
    assert by_group["north"]["cvTrajectoryStatus"] == "pending"


def test_global_row_uses_ungrouped_fold_series_when_it_is_the_only_row(client, tmp_path):
    """When "global" is the model's only ungrouped row, it names the same
    series as the group-less fold rows and carries it."""
    folds = [0.81, 0.77, 0.92, 0.85]
    payload = _single_series_payload(
        folds,
        [_stat(0.88, "test", group="global"), _stat(0.95, "test", group="north")],
    )
    _write_result(tmp_path / "results", "job11", payload)

    resp = client.get("/api/results/job11/leaderboard")
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    by_group = {r["group"]: r for r in rows if r["model_id"] == "wfA"}

    assert set(by_group) == {"global", "north"}
    assert by_group["global"]["cvTrajectoryStatus"] == "per_fold"
    assert by_group["global"]["cvTrajectory"] == pytest.approx(folds)
    assert by_group["north"]["cvTrajectory"] is None
