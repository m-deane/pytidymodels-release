"""Regression tests for WORK-UNIT B2 (dashboard review 2026-07-02, C4/E4).

C4-server: a standard run's persisted ``stats``/``model_stats`` used to carry
ONLY split="train" metric rows even though the executor computed real test
metrics — the wide ``test_rmse``/``test_mae``/... dict it appended has no
``metric``/``value``/``split`` keys at all, so every downstream long-format
reader (``results.py``'s ``_stat_value``, the leaderboard) could never find a
``split="test"`` row. ``GET /api/results/{job}/leaderboard`` therefore served
``test_rmse: null`` / ``rank: null`` for every model. The fix
(``_test_metrics_to_long_rows`` in ``services/workflow_executor.py``) expands
that wide dict into the same long-format rows ``extract_outputs()`` emits for
train, so the leaderboard finds real test-split values.

E4-backend: two new leaderboard scoring endpoints —
``POST /api/results/{job_id}/desirability`` (Derringer-Suich, mirrors
``WorkflowSetResults.desirability()``) and
``GET /api/results/{job_id}/pareto`` (NSGA-II front, mirrors
``WorkflowSetResults.pareto()`` via the canonical
``py_recipes.utils.nsga2.fast_non_dominated_sort`` primitive) — computed over
per-model TEST-split stats, falling back to TRAIN-split (flagged
``"split": "train"`` per row) when a job has none.

These tests exercise the REAL executor helper and the REAL FastAPI routes
(via a temporary, isolated RESULTS_DIR) — no mocking of the code under test.
"""

import json
import math
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import _test_metrics_to_long_rows  # noqa: E402


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------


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


def _write_result(tmp_path, job_id, payload):
    with open(tmp_path / "results" / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


# ---------------------------------------------------------------------------
# Item 1 (C4-server) — test-split stats emission
# ---------------------------------------------------------------------------


def test_test_metrics_to_long_rows_expands_wide_dict_to_metric_value_split():
    """Unit test: the wide test_metrics dict expands to real long-format rows.

    Every finite ``test_*`` key becomes one row with explicit
    ``metric``/``value``/``split="test"`` — the exact schema
    ``results.py``'s ``_stat_value``/leaderboard reads for train-split rows.
    """
    wide = {
        "wflow_id": "wfA",
        "model_id": "wfA | linear_reg",
        "fit_mode": "standard",
        "test_rmse": 1.23,
        "test_mae": 0.98,
        "test_rsq": 0.91,
        "test_mape": float("nan"),  # non-finite -> must be dropped, never fabricated
    }

    rows = _test_metrics_to_long_rows(wide)

    by_metric = {r["metric"]: r for r in rows}
    assert "mape" not in by_metric, "non-finite metric values must never be emitted"
    assert by_metric["rmse"]["value"] == pytest.approx(1.23)
    assert by_metric["rmse"]["split"] == "test"
    assert by_metric["rmse"]["wflow_id"] == "wfA"
    assert by_metric["rmse"]["model_id"] == "wfA | linear_reg"
    assert by_metric["mae"]["value"] == pytest.approx(0.98)
    assert by_metric["mae"]["split"] == "test"
    # rsq is stored under the short name (aliased against r_squared downstream).
    assert by_metric["rsq"]["value"] == pytest.approx(0.91)


def test_test_metrics_to_long_rows_empty_when_no_finite_values():
    """A test_metrics dict with only non-finite/absent values expands to nothing
    (never fabricates a metric row)."""
    wide = {"wflow_id": "wf1", "model_id": "wf1 | linear_reg", "fit_mode": "standard"}
    assert _test_metrics_to_long_rows(wide) == []


def test_leaderboard_serves_real_test_metrics_and_rank_for_every_model(client, tmp_path):
    """Acceptance test for C4-server: fixture stats+outputs -> the leaderboard
    response has non-null test metrics AND a real rank, one row per model.

    Reproduces the exact pre-fix shape (train-split long rows + the wide
    test_metrics dict with no metric/value/split) alongside the NEW long rows
    ``_test_metrics_to_long_rows`` now emits, using the REAL executor helper —
    so this is an end-to-end check of the executor -> leaderboard contract,
    not a hand-typed guess at the fix's output.
    """
    wide_a = {
        "wflow_id": "wfA",
        "model_id": "wfA | linear_reg",
        "fit_mode": "standard",
        "test_rmse": 0.50,
        "test_mae": 0.30,
        "test_rsq": 0.91,
    }
    wide_b = {
        "wflow_id": "wfB",
        "model_id": "wfB | rand_forest",
        "fit_mode": "standard",
        "test_rmse": 1.20,
        "test_mae": 0.80,
        "test_rsq": 0.60,
    }

    stats = [
        # Pre-existing library train-split rows (extract_outputs()).
        {
            "metric": "rmse",
            "value": 0.65,
            "split": "train",
            "model": "linear_reg",
            "wflow_id": "wfA",
            "model_id": "wfA | linear_reg",
        },
        {
            "metric": "rmse",
            "value": 1.40,
            "split": "train",
            "model": "rand_forest",
            "wflow_id": "wfB",
            "model_id": "wfB | rand_forest",
        },
        # The wide dicts themselves are still appended (unchanged legacy
        # behaviour — some readers use them directly by column name).
        wide_a,
        wide_b,
        # C4-server fix: the expanded long-format test-split rows.
        *_test_metrics_to_long_rows(wide_a),
        *_test_metrics_to_long_rows(wide_b),
    ]

    _write_result(
        tmp_path,
        "job_c4",
        {
            "outputs": [],
            "coefficients": [],
            "stats": stats,
            "model_stats": stats,
            "metadata": {"tuning_method": "none"},
        },
    )

    resp = client.get("/api/results/job_c4/leaderboard")
    assert resp.status_code == 200
    body = resp.json()
    rows = body["rows"]

    assert len(rows) == 2, "one leaderboard row per model, no duplicates"
    by_id = {r["model_id"]: r for r in rows}

    # Both models now carry REAL (non-null) test metrics...
    assert by_id["wfA | linear_reg"]["test_rmse"] == pytest.approx(0.50)
    assert by_id["wfA | linear_reg"]["test_rsq"] == pytest.approx(0.91)
    assert by_id["wfB | rand_forest"]["test_rmse"] == pytest.approx(1.20)
    assert by_id["wfB | rand_forest"]["test_rsq"] == pytest.approx(0.60)

    # ...and a REAL rank (never null) since a primary value is present.
    assert by_id["wfA | linear_reg"]["rank"] == 1  # lower test_rmse ranks first
    assert by_id["wfB | rand_forest"]["rank"] == 2
    for r in rows:
        assert r["rank"] is not None
        assert r["test_rmse"] is not None


# ---------------------------------------------------------------------------
# Item 2 (E4-backend) — desirability + pareto scoring endpoints
# ---------------------------------------------------------------------------


def _stats_two_models_test_split():
    """Two models with known test-split rmse/r_squared for hand-checked scoring."""
    return [
        {"metric": "rmse", "value": 0.50, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "r_squared", "value": 0.91, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "rmse", "value": 1.20, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "r_squared", "value": 0.60, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
    ]


def test_desirability_hand_checked_scores_and_zero_tolerance(client, tmp_path):
    """3 models, hand-computed Derringer-Suich scores.

    targets: rmse minimize [low=0.5, high=2.0]; r_squared maximize [low=0, high=1].
      A: rmse=1.0 -> d_rmse=(2.0-1.0)/1.5=0.6667; r2=0.9 -> d_r2=0.9
         overall = sqrt(0.6667*0.9) = sqrt(0.6) = 0.774597
      B: rmse=2.0 (>= high) -> d_rmse=0.0 (ZERO-TOLERANCE) even though r2=0.5 is decent
         overall = 0.0
      C: rmse=0.5 (<= low) -> d_rmse=1.0; r2=0.4 -> d_r2=0.4
         overall = sqrt(1.0*0.4) = sqrt(0.4) = 0.632456
    Expected order (desc desirability): A > C > B, with B's score exactly 0.
    """
    stats = [
        {"metric": "rmse", "value": 1.0, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "r_squared", "value": 0.9, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "rmse", "value": 2.0, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "r_squared", "value": 0.5, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "rmse", "value": 0.5, "split": "test", "model": "boost_tree",
         "wflow_id": "wfC", "model_id": "wfC | boost_tree"},
        {"metric": "r_squared", "value": 0.4, "split": "test", "model": "boost_tree",
         "wflow_id": "wfC", "model_id": "wfC | boost_tree"},
    ]
    _write_result(
        tmp_path, "job_desire",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    body = {
        "targets": {
            "rmse": {"goal": "minimize", "low": 0.5, "high": 2.0},
            "r_squared": {"goal": "maximize", "low": 0.0, "high": 1.0},
        }
    }
    resp = client.post("/api/results/job_desire/desirability", json=body)
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    assert len(rows) == 3

    by_id = {r["model_id"]: r for r in rows}
    a, b, c = (
        by_id["wfA | linear_reg"],
        by_id["wfB | rand_forest"],
        by_id["wfC | boost_tree"],
    )

    assert a["d_rmse"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert a["d_r_squared"] == pytest.approx(0.9, abs=1e-6)
    assert a["desirability"] == pytest.approx(math.sqrt(0.6), abs=1e-6)

    assert b["d_rmse"] == pytest.approx(0.0, abs=1e-9)
    assert b["desirability"] == pytest.approx(0.0, abs=1e-9), (
        "zero-tolerance: one metric at the unacceptable bound must zero the "
        "whole composite even though the other metric (r2=0.5) is decent"
    )

    assert c["d_rmse"] == pytest.approx(1.0, abs=1e-6)
    assert c["d_r_squared"] == pytest.approx(0.4, abs=1e-6)
    assert c["desirability"] == pytest.approx(math.sqrt(0.4), abs=1e-6)

    # Sorted descending by desirability: A > C > B (NOT the raw rmse order).
    assert [r["model_id"] for r in rows] == [
        "wfA | linear_reg",
        "wfC | boost_tree",
        "wfB | rand_forest",
    ]


def test_pareto_hand_checked_three_model_tradeoff(client, tmp_path):
    """3 models with a genuine multi-objective tradeoff (not a dominance chain).

      A: rmse=1.0, r2=0.9   (balanced)
      B: rmse=2.0, r2=0.5   (worse than A on BOTH -> dominated by A)
      C: rmse=0.5, r2=0.4   (better rmse than A, worse r2 -> non-dominated vs A)

    A does not dominate C (C has better rmse); C does not dominate A (A has
    better r2) -> both are pareto_rank 0. B is uniformly worse than A on both
    metrics -> dominated, pareto_rank 1.
    """
    stats = [
        {"metric": "rmse", "value": 1.0, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "r_squared", "value": 0.9, "split": "test", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "rmse", "value": 2.0, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "r_squared", "value": 0.5, "split": "test", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "rmse", "value": 0.5, "split": "test", "model": "boost_tree",
         "wflow_id": "wfC", "model_id": "wfC | boost_tree"},
        {"metric": "r_squared", "value": 0.4, "split": "test", "model": "boost_tree",
         "wflow_id": "wfC", "model_id": "wfC | boost_tree"},
    ]
    _write_result(
        tmp_path, "job_pareto3",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    resp = client.get(
        "/api/results/job_pareto3/pareto",
        params={"metrics": "rmse:minimize,r_squared:maximize"},
    )
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    by_id = {r["model_id"]: r for r in rows}

    assert by_id["wfA | linear_reg"]["pareto_rank"] == 0
    assert by_id["wfC | boost_tree"]["pareto_rank"] == 0
    assert by_id["wfB | rand_forest"]["pareto_rank"] == 1


def test_pareto_two_model_simple_domination(client, tmp_path):
    """Simple 2-model case: A dominates B on both metrics -> rank 0 vs rank 1."""
    stats = _stats_two_models_test_split()
    _write_result(
        tmp_path, "job_pareto2",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    resp = client.get(
        "/api/results/job_pareto2/pareto",
        params={"metrics": "rmse:minimize,r_squared:maximize"},
    )
    assert resp.status_code == 200
    rows = resp.json()["rows"]
    by_id = {r["model_id"]: r for r in rows}
    assert by_id["wfA | linear_reg"]["pareto_rank"] == 0
    assert by_id["wfB | rand_forest"]["pareto_rank"] == 1
    assert by_id["wfA | linear_reg"]["rmse"] == pytest.approx(0.50)
    assert by_id["wfB | rand_forest"]["r_squared"] == pytest.approx(0.60)


def test_desirability_and_pareto_fall_back_to_train_split_and_flag_it(client, tmp_path):
    """A job with NO test-split rows at all still scores (from train), and each
    row reports the fallback via "split": "train" — never silently mixed."""
    stats = [
        {"metric": "rmse", "value": 0.80, "split": "train", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "r_squared", "value": 0.85, "split": "train", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
        {"metric": "rmse", "value": 1.50, "split": "train", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
        {"metric": "r_squared", "value": 0.55, "split": "train", "model": "rand_forest",
         "wflow_id": "wfB", "model_id": "wfB | rand_forest"},
    ]
    _write_result(
        tmp_path, "job_trainfallback",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    desire_resp = client.post(
        "/api/results/job_trainfallback/desirability",
        json={"targets": {"rmse": {"goal": "minimize", "low": 0.5, "high": 2.0}}},
    )
    assert desire_resp.status_code == 200
    desire_rows = desire_resp.json()["rows"]
    assert len(desire_rows) == 2
    assert all(r["split"] == "train" for r in desire_rows)

    pareto_resp = client.get(
        "/api/results/job_trainfallback/pareto",
        params={"metrics": "rmse:minimize"},
    )
    assert pareto_resp.status_code == 200
    pareto_rows = pareto_resp.json()["rows"]
    assert len(pareto_rows) == 2
    assert all(r["split"] == "train" for r in pareto_rows)


def test_desirability_missing_job_returns_404(client):
    """A job_id with no results file on disk -> 404 (frontend hides the control)."""
    resp = client.post(
        "/api/results/no_such_job/desirability",
        json={"targets": {"rmse": {"goal": "minimize", "low": 0.5, "high": 2.0}}},
    )
    assert resp.status_code == 404


def test_pareto_missing_job_returns_404(client):
    """A job_id with no results file on disk -> 404 (frontend hides the control)."""
    resp = client.get(
        "/api/results/no_such_job/pareto",
        params={"metrics": "rmse:minimize"},
    )
    assert resp.status_code == 404


def test_desirability_empty_job_no_matching_metrics_returns_404(client, tmp_path):
    """A job that EXISTS but carries none of the requested metrics degrades to
    404 (never a fabricated empty-but-200 score) so the frontend hides the
    control exactly like the missing-job case."""
    stats = [
        {"metric": "aic", "value": 123.4, "split": "train", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
    ]
    _write_result(
        tmp_path, "job_empty",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    resp = client.post(
        "/api/results/job_empty/desirability",
        json={"targets": {"rmse": {"goal": "minimize", "low": 0.5, "high": 2.0}}},
    )
    assert resp.status_code == 404


def test_pareto_empty_job_no_matching_metrics_returns_404(client, tmp_path):
    """Same graceful-degradation contract for the pareto endpoint."""
    stats = [
        {"metric": "aic", "value": 123.4, "split": "train", "model": "linear_reg",
         "wflow_id": "wfA", "model_id": "wfA | linear_reg"},
    ]
    _write_result(
        tmp_path, "job_empty2",
        {"outputs": [], "coefficients": [], "stats": stats, "model_stats": [],
         "metadata": {"tuning_method": "none"}},
    )

    resp = client.get(
        "/api/results/job_empty2/pareto",
        params={"metrics": "rmse:minimize"},
    )
    assert resp.status_code == 404


def test_desirability_rejects_empty_targets(client, tmp_path):
    """An empty targets dict is a client error, not a 500 or a silent no-op."""
    _write_result(
        tmp_path, "job_badreq",
        {"outputs": [], "coefficients": [], "stats": _stats_two_models_test_split(),
         "model_stats": [], "metadata": {"tuning_method": "none"}},
    )
    resp = client.post("/api/results/job_badreq/desirability", json={"targets": {}})
    assert resp.status_code == 400


def test_pareto_rejects_malformed_metrics_query(client, tmp_path):
    """A metrics query missing the ':goal' suffix is a client error, not a 500."""
    _write_result(
        tmp_path, "job_badquery",
        {"outputs": [], "coefficients": [], "stats": _stats_two_models_test_split(),
         "model_stats": [], "metadata": {"tuning_method": "none"}},
    )
    resp = client.get(
        "/api/results/job_badquery/pareto",
        params={"metrics": "rmse_no_goal"},
    )
    assert resp.status_code == 400


def _stats_two_series():
    """Two models on two series of very different scale (refinery-like)."""
    rows = []
    for group, model, rmse, r2 in [
        ("Algeria", "linear_reg", 150.0, 0.30),
        ("Algeria", "rand_forest", 160.0, 0.20),
        ("Denmark", "linear_reg", 15.0, 0.50),
        ("Denmark", "rand_forest", 13.0, 0.60),
    ]:
        wf = f"wf_{model}"
        for metric, value in (("rmse", rmse), ("r_squared", r2)):
            rows.append(
                {"metric": metric, "value": value, "split": "test", "model": model,
                 "wflow_id": wf, "model_id": f"{wf} | {model}", "group": group}
            )
    return rows


def test_desirability_group_targets_score_each_series_on_its_own_bounds(client, tmp_path):
    """Per-group ramps: each series' best model scores 1 and ranks 1 in its group.

    With the pooled bounds rmse [13, 160] the Algeria models (rmse 150/160)
    score near 0 whatever their quality, because their series has a larger
    scale. Per-group bounds compare each model only with its own series.
    """
    _write_result(
        tmp_path, "job_groups",
        {"outputs": [], "coefficients": [], "stats": _stats_two_series(),
         "model_stats": [], "metadata": {"tuning_method": "none"}},
    )
    pooled = {
        "rmse": {"goal": "minimize", "low": 13.0, "high": 160.0},
        "r_squared": {"goal": "maximize", "low": 0.2, "high": 0.6},
    }
    body = {
        "targets": pooled,
        "group_targets": {
            "Algeria": {
                "rmse": {"goal": "minimize", "low": 150.0, "high": 160.0},
                "r_squared": {"goal": "maximize", "low": 0.2, "high": 0.3},
            },
            "Denmark": {
                "rmse": {"goal": "minimize", "low": 13.0, "high": 15.0},
                "r_squared": {"goal": "maximize", "low": 0.5, "high": 0.6},
            },
        },
    }
    rows = client.post("/api/results/job_groups/desirability", json=body).json()["rows"]
    by_key = {(r["group"], r["model"]): r for r in rows}

    assert by_key[("Algeria", "linear_reg")]["desirability"] == pytest.approx(1.0)
    assert by_key[("Algeria", "rand_forest")]["desirability"] == pytest.approx(0.0)
    assert by_key[("Denmark", "rand_forest")]["desirability"] == pytest.approx(1.0)
    assert by_key[("Denmark", "linear_reg")]["desirability"] == pytest.approx(0.0)
    assert {r["bounds"] for r in rows} == {"group"}
    # Rank restarts within each group; rows come grouped.
    assert [(r["group"], r["rank"]) for r in rows] == [
        ("Algeria", 1), ("Algeria", 2), ("Denmark", 1), ("Denmark", 2),
    ]

    # Without group_targets the shared ramp ranks across series (unchanged).
    rows = client.post(
        "/api/results/job_groups/desirability", json={"targets": pooled}
    ).json()["rows"]
    assert {r["bounds"] for r in rows} == {"pooled"}
    assert [r["rank"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["group"] == "Denmark"


def test_desirability_rejects_degenerate_group_target(client, tmp_path):
    _write_result(
        tmp_path, "job_groups_bad",
        {"outputs": [], "coefficients": [], "stats": _stats_two_series(),
         "model_stats": [], "metadata": {"tuning_method": "none"}},
    )
    body = {
        "targets": {"rmse": {"goal": "minimize", "low": 13.0, "high": 160.0}},
        "group_targets": {"Algeria": {"rmse": {"goal": "minimize", "low": 5.0, "high": 5.0}}},
    }
    resp = client.post("/api/results/job_groups_bad/desirability", json=body)
    assert resp.status_code == 400
    assert "group_targets['Algeria']['rmse']" in resp.json()["detail"]
