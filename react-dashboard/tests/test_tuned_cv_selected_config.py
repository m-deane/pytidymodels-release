"""The CV view of a tuned model is the CV of the configuration the run selected.

A tuned run scores every candidate configuration on the same walk-forward
folds, then refits the one ``select_best`` picks. The Model Details CV Folds
view, the leaderboard sparkline and the CV RMSE must describe that selected
configuration: not the configuration with the lowest id, and not the mean over
every candidate.

Real run: linear_reg (sklearn) with ``penalty`` tuned over a 3-level log grid
on the Algeria rows of ``_md/__data/refinery_margins.csv``, 4 walk-forward
folds. On this data the best penalty is the largest level, config_003.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
MODEL = "formula_1_linear_reg"


@pytest.fixture(scope="module")
def tuned_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tuned")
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
    job_id = "4c9e2b71-5a3f-4d8e-b0c6-7f1a2e9d3b58"
    executor.save_results(executor.execute(), job_id)
    with open(results_dir / f"{job_id}.json") as f:
        results = json.load(f)
    return results_dir, job_id, results


def _fold_means(results):
    """Per-config mean RMSE over the persisted folds of the model."""
    folds = pd.DataFrame(
        [r for r in results["cv_fold_metrics"] if r["metric"] == "rmse" and r["model_id"] == MODEL]
    )
    return folds, folds.groupby("config")["value"].mean()


def test_the_fold_rows_mark_the_selected_configuration(tuned_run):
    _dir, _job, results = tuned_run
    folds, means = _fold_means(results)
    assert len(means) == 3
    selected = folds.loc[folds["selected"] == True, "config"].unique()  # noqa: E712
    assert list(selected) == [means.idxmin()]
    # The case this guards: the best configuration is not the first one.
    assert means.idxmin() != "config_001"
    # The refitted model carries the selected configuration's penalty.
    landscape_best = results["tune_landscape"]["best_params"]["penalty"]
    penalties = sorted({c["params"]["penalty"] for c in results["tune_landscape"]["combinations"]})
    assert landscape_best == pytest.approx(penalties[int(means.idxmin()[-3:]) - 1])


def test_cv_rmse_is_the_selected_configuration_mean(tuned_run):
    _dir, _job, results = tuned_run
    _folds, means = _fold_means(results)
    cv_rmse = [
        s["value"]
        for s in results["stats"]
        if s.get("model_id") == MODEL and s.get("metric") == "rmse" and s.get("split") == "cv"
    ]
    assert cv_rmse == [pytest.approx(means.min(), rel=1e-12)]
    assert cv_rmse[0] != pytest.approx(means.mean(), rel=1e-9)


def test_leaderboard_series_is_the_selected_configuration(tuned_run, monkeypatch):
    results_dir, job_id, results = tuned_run
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()
    from main import app

    folds, means = _fold_means(results)
    best = means.idxmin()
    expected = (
        folds[folds["config"] == best]
        .assign(order=lambda d: d["fold"].str.extract(r"(\d+)", expand=False).astype(int))
        .sort_values("order")["value"]
        .tolist()
    )
    resp = TestClient(app).get(f"/api/results/{job_id}/leaderboard?primary_metric=cv_rmse")
    assert resp.status_code == 200
    rows = [r for r in resp.json()["rows"] if r["cvTrajectoryStatus"] == "per_fold"]
    assert [r["model_id"] for r in rows] == [MODEL]
    assert rows[0]["cvTrajectory"] == pytest.approx(expected)
    assert rows[0]["cv_rmse"] == pytest.approx(means.min(), rel=1e-12)
    results_mod._results_cache.clear()
