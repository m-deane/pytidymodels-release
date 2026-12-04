"""What-If reads the fitted workflows that are on disk now, not an older copy.

``POST /api/residuals/fit`` rewrites ``{job}_fitted.pkl`` with residual-corrected
fits. What-If keeps the unpickled file in memory per job, so it has to notice
that the file changed. The run here is a real nested ``linear_reg`` on two
groups whose outcome has a step the linear fit cannot follow; a decision-tree
residual stage then moves the prediction by several units.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.whatif as whatif_mod  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

JOB = "7a1d3c5e-9b2f-4e6a-8c0d-1f2e3d4c5b01"
POINT = {"x": 2.5}


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frames = []
    for group, level in (("A", 3.0), ("B", 10.0)):
        x = np.linspace(-3.0, 3.0, 120)
        rng.shuffle(x)
        y = level + 0.05 * x + 6.0 * (np.abs(x) > 1.5) + rng.normal(0.0, 0.05, len(x))
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=len(x), freq="D"),
                    "site": group,
                    "x": x,
                    "y": y,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["date", "site"], kind="stable").reset_index(drop=True)


CONFIG = {
    "column_roles": {"target": "y", "date": "date", "group": "site", "predictors": ["x"]},
    "split_config": {"type": "initial_time_split", "prop": 0.8},
    "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
    "models": [
        {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
    ],
    "workflow_set": {"mode": "cross", "fit_mode": "nested", "per_group_prep": True},
    "tuning": {"method": "none"},
    "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
    "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
    "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    data_path = tmp_path / "panel.csv"
    _panel().to_csv(data_path, index=False)
    execute_workflow_sync(str(data_path), CONFIG, results_dir, JOB)
    assert (results_dir / f"{JOB}_fitted.pkl").exists()
    assert (results_dir / f"{JOB}_nested.pkl").exists()

    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    whatif_mod._fitted_wf_cache.clear()
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    whatif_mod._fitted_wf_cache.clear()
    results_mod._results_cache.clear()


def _whatif(client) -> float:
    response = client.post(
        "/api/whatif/predict",
        json={
            "workflow_id": JOB,
            "group_val": "A",
            "features": POINT,
            "include_intervals": False,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["prediction"]


def _group_a_prediction_on_disk() -> float:
    """Group A's prediction from the fit the file holds now."""
    fits = joblib.load(settings.RESULTS_DIR / f"{JOB}_fitted.pkl")
    key = next(k for k in fits if k.endswith("__A"))
    return float(fits[key].predict(pd.DataFrame([POINT]))[".pred"].iloc[0])


def test_whatif_serves_the_residual_corrected_fit_after_a_residual_fit(client):
    before = _whatif(client)
    assert before == pytest.approx(_group_a_prediction_on_disk(), rel=1e-9)

    fitted = client.post(
        "/api/residuals/fit",
        json={"workflow_id": JOB, "residual_model": {"model_type": "decision_tree"}},
    )
    assert fitted.status_code == 200, fitted.text
    assert "What-If" in fitted.json()["message"]

    on_disk = _group_a_prediction_on_disk()
    # The residual stage learned the step: the file's fit no longer predicts
    # what the base fit did.
    assert abs(on_disk - before) > 1.0

    after = _whatif(client)
    assert after == pytest.approx(on_disk, rel=1e-9)


def test_an_unchanged_file_is_unpickled_once(client):
    first = whatif_mod._load_fitted_workflows(JOB)
    assert whatif_mod._load_fitted_workflows(JOB) is first


def test_a_rewritten_file_is_read_again(client):
    first = whatif_mod._load_fitted_workflows(JOB)
    path = settings.RESULTS_DIR / f"{JOB}_fitted.pkl"
    key = next(k for k in first if k.endswith("__A"))
    joblib.dump({key: first[key]}, path)

    second = whatif_mod._load_fitted_workflows(JOB)
    assert second is not first
    assert list(second) == [key]
