"""CV Folds view: every stored fold metric, with folds a reader can place.

The view drew one metric (RMSE) with bars named "Fold 1..N" although the run
stores every metric per fold. The leaderboard row now carries ``cvFolds``:
each stored metric's per-fold points with the fold label the run stored, and
the fold's assessment rows and dates when the folds are blocks of time.

Real run: linear_reg (sklearn) with ``penalty`` tuned on 4 walk-forward folds
of the Algeria rows of ``_md/__data/refinery_margins.csv``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from py_rsample import time_series_cv, vfold_cv  # noqa: E402
from services.cv_fold_windows import cv_fold_windows  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
MODEL = "formula_1_linear_reg"
JOB = "7d1f3a52-9c4e-4b6a-8e2d-1a5c7f9b3e60"


def _monthly(n: int = 48) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "date": pd.date_range("2018-01-01", periods=n, freq="MS"),
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
        }
    )


def test_walk_forward_folds_get_their_assessment_dates():
    frame = _monthly()
    folds = time_series_cv(frame, date_column="date", initial=24, assess=6, skip=6, cumulative=True)
    windows = cv_fold_windows(folds, "date")
    assert list(windows) == [f"Fold{i:02d}" for i in range(1, len(folds) + 1)]
    for label, split in zip(windows, folds):
        assessed = split.testing()
        assert windows[label] == {
            "assess_n": len(assessed),
            "assess_start": pd.Timestamp(assessed["date"].min()).isoformat(),
            "assess_end": pd.Timestamp(assessed["date"].max()).isoformat(),
        }


def test_shuffled_folds_get_a_row_count_and_no_dates():
    frame = _monthly()
    folds = vfold_cv(frame, v=4, seed=1)
    windows = cv_fold_windows(folds, "date")
    assert len(windows) == 4
    for label, split in zip(windows, folds):
        assert windows[label] == {"assess_n": len(split.testing())}


def test_resamples_that_cannot_be_read_give_no_windows():
    assert cv_fold_windows(None, "date") == {}
    assert cv_fold_windows([object()], "date") == {}


@pytest.fixture(scope="module")
def tuned_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("folds")
    data = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv")
    frame = data[data["country"] == "Algeria"].drop(columns=["country"]).reset_index(drop=True)
    path = tmp / "algeria.csv"
    frame.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(PREDICTORS), "steps": []}
        ],
        "models": [
            {
                "name": "Linear Regression",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {"penalty": {"type": "tune", "range": [0.001, 1.0], "scale": "log"}},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
        "tuning": {"method": "tune_grid", "grid_levels": 3},
        "cv": {
            "type": "time_series_cv",
            "enabled": True,
            "include_cv_metrics": False,
            "initial": 60,
            "assess": 12,
            "skip": 12,
            "slices": 4,
            "cumulative": True,
        },
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    results_dir = tmp / "results"
    results_dir.mkdir()
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=results_dir)
    executor.save_results(executor.execute(), JOB)
    with open(results_dir / f"{JOB}.json") as f:
        results = json.load(f)
    return results_dir, results, frame


@pytest.fixture
def client(tuned_run, monkeypatch):
    results_dir, _results, _frame = tuned_run
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()
    app = FastAPI()
    app.include_router(results_mod.router, prefix="/api/results")
    yield TestClient(app)
    results_mod._results_cache.clear()


def test_fold_rows_record_the_rows_each_fold_was_scored_on(tuned_run):
    _dir, results, frame = tuned_run
    rows = [r for r in results["cv_fold_metrics"] if r["model_id"] == MODEL]
    assert rows and all("assess_start" in r and "assess_end" in r for r in rows)
    assert {r["assess_n"] for r in rows} == {12}
    # Tuning folds are cut from the training rows only (the first 80%).
    train_end = pd.Timestamp(frame["date"].iloc[int(len(frame) * 0.8) - 1])
    assert max(pd.Timestamp(r["assess_end"]) for r in rows) <= train_end
    by_fold = {r["fold"]: (r["assess_start"], r["assess_end"]) for r in rows}
    starts = [pd.Timestamp(by_fold[f][0]) for f in sorted(by_fold)]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)


def test_leaderboard_row_carries_every_stored_fold_metric(client, tuned_run):
    _dir, results, _frame = tuned_run
    body = client.get(f"/api/results/{JOB}/leaderboard?primary_metric=cv_rmse").json()
    row = next(r for r in body["rows"] if r["model_id"] == MODEL and r["cvTrajectory"])
    stored_metrics = {r["metric"] for r in results["cv_fold_metrics"] if r["model_id"] == MODEL}
    assert len(stored_metrics) > 1
    assert set(row["cvFolds"]) == stored_metrics
    # The RMSE points are the sparkline's values, fold by fold.
    assert [p["value"] for p in row["cvFolds"]["rmse"]] == row["cvTrajectory"]
    # Each point is one fold of the selected configuration, labelled as stored.
    selected = [
        r
        for r in results["cv_fold_metrics"]
        if r["model_id"] == MODEL and r["metric"] == "mae" and r.get("selected")
    ]
    selected.sort(key=lambda r: r["fold"])
    assert [(p["fold"], p["value"]) for p in row["cvFolds"]["mae"]] == [
        (r["fold"], r["value"]) for r in selected
    ]
    assert [(p["start"], p["end"], p["n"]) for p in row["cvFolds"]["mae"]] == [
        (r["assess_start"], r["assess_end"], r["assess_n"]) for r in selected
    ]


def test_rows_without_fold_data_carry_no_fold_points(client):
    body = client.get(f"/api/results/{JOB}/leaderboard").json()
    for row in body["rows"]:
        if row["cvTrajectory"] is None:
            assert row["cvFolds"] is None
