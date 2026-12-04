"""AutoML scores are cross-validation means and are saved as such.

``auto_ml`` ranks workflows on resample means; an AutoML run has no held-out
test split (its output rows are a refit on every row, tagged ``train``). The
saved stats therefore carry ``split == "cv"`` and the metric names the standard
executor uses for resample metrics (``rmse``, ``rmse_std``), never ``test`` /
``test_rmse``. The real app, the real upload and the real ``auto_ml`` run here.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

import api.routes.results as results_mod  # noqa: E402
from api.routes import automl as automl_mod  # noqa: E402
from api.routes import data as data_routes  # noqa: E402
from api.routes.automl import _save_automl_results  # noqa: E402
from config import settings  # noqa: E402
from services.run_history import best_primary_score  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(settings, name, folder)
    before = set(data_routes._data_cache)
    results_mod._results_cache.clear()
    from main import app

    try:
        yield TestClient(app)
    finally:
        # The build route allows ten calls a minute per client and the other
        # AutoML test files use all ten: hand the allowance back.
        automl_mod.limiter.reset()
        results_mod._results_cache.clear()
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _frame(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {"x": x, "z": rng.normal(size=n), "sales": 2 * x + rng.normal(scale=0.1, size=n)}
    )


def test_a_real_automl_run_saves_its_scores_as_cv(client):
    buf = io.StringIO()
    _frame().to_csv(buf, index=False)
    upload = client.post(
        "/api/data/upload", files={"file": ("a.csv", buf.getvalue().encode(), "text/csv")}
    )
    assert upload.status_code == 200, upload.text
    build = client.post(
        "/api/automl/build",
        json={"file_id": upload.json()["file_id"], "preset": "quick", "outcome": "sales"},
    )
    assert build.status_code == 200, build.text
    body = build.json()
    leaderboard = {row["wflow_id"]: row for row in body["leaderboard"]}
    assert leaderboard

    stats = client.get(f"/api/results/{body['job_id']}/stats").json()
    assert stats
    assert {row["split"] for row in stats} == {"cv"}
    assert not [row["metric"] for row in stats if row["metric"].startswith("test_")]

    for wflow_id, entry in leaderboard.items():
        rows = {row["metric"]: row["value"] for row in stats if row["wflow_id"] == wflow_id}
        assert rows["rmse"] == pytest.approx(entry["rmse_mean"], rel=1e-12)
        assert rows["rmse_std"] == pytest.approx(entry["rmse_std"], rel=1e-12)

    # The only observation rows are the refit on every row: no test split exists.
    outputs = client.get(f"/api/results/{body['job_id']}/outputs?limit=100000").json()
    rows = outputs["data"] if isinstance(outputs, dict) and "data" in outputs else outputs
    assert rows and {row["split"] for row in rows} == {"train"}

    # Readers that prefer holdout over CV now see the score for what it is.
    best = best_primary_score(stats, "rmse")
    assert best["split"] == "cv"
    winner = min(leaderboard, key=lambda name: leaderboard[name]["rmse_mean"])
    assert best["model"] == winner
    assert best["value"] == pytest.approx(leaderboard[winner]["rmse_mean"], rel=1e-12)


def test_saved_rows_follow_the_executor_cv_naming(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    leaderboard = [
        {
            "rank": 1,
            "wflow_id": "recipe_0_linear_reg",
            "preprocessor": "recipe_0",
            "model": "linear_reg",
            "rmse_mean": 0.95,
            "rmse_std": 0.05,
            "rmse_n": 5,
            "mae_mean": 0.7,
            "mae_std": 0.04,
            "mae_n": 5,
        }
    ]
    _save_automl_results("job-cv", leaderboard, {"n_rows": 100}, "quick", metric_name="rmse")
    saved = json.loads((tmp_path / "job-cv.json").read_text())

    by_metric = {}
    for row in saved["stats"]:
        assert row["split"] == "cv"
        by_metric.setdefault(row["metric"], []).append(row["value"])
    # One row per metric: the mean under the bare metric name, as the executor
    # writes resample means, with the spread and fold count beside it.
    assert by_metric == {
        "rmse": [0.95],
        "rmse_std": [0.05],
        "rmse_n": [5.0],
        "mae": [0.7],
        "mae_std": [0.04],
        "mae_n": [5.0],
        "rank": [1],
    }
    assert saved["model_stats"] == [
        {
            "wflow_id": "recipe_0_linear_reg",
            "metric": "rmse",
            "value": 0.95,
            "split": "cv",
            "source": "automl",
        }
    ]
