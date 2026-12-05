"""A nested run has one model per group and no pooled model.

The executor saves each group's fit under ``"<wf_id>__<group>"`` and also keeps
the first group's fit under the bare ``"<wf_id>"`` (spec-only readers such as
the backtest route use it). Readers that score or explain rows used that bare
key as if it were a pooled model:

- "Compute SHAP" for one group explained every group's rows with the first
  group's model and saved the rows with ``group=None``;
- What-If / Optimise with no group predicted every group with the first
  group's model;
- the simple and stacked ensembles blended the first group's fits over every
  group's test rows.

Separately, a recipe with ``step_lag`` made "Compute SHAP" fail with a 422,
because the rows went to the model without the recipe (the lag columns were
missing at forge).

Every run here is a real ``execute_workflow_sync`` run on a two-group panel
whose groups sit at very different levels, and SHAP is the real shap engine.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

pytest.importorskip("shap")

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.whatif as whatif_mod  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

NESTED_JOB = "5c0e2a91-7d3b-4f18-9a6e-2b4c6d8e0f11"
LAG_JOB = "5c0e2a91-7d3b-4f18-9a6e-2b4c6d8e0f22"
LEVELS = {"Low": 10.0, "High": 1000.0}


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for group, level in LEVELS.items():
        n = 120
        x = rng.normal(size=n)
        y = level + 5.0 * x + rng.normal(0.0, 0.5, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                    "site": group,
                    "x": x,
                    "y": y,
                }
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["date", "site"], kind="stable").reset_index(drop=True)


def _config(fit_mode: str, steps: list, models: list) -> dict:
    return {
        "column_roles": {"target": "y", "date": "date", "group": "site", "predictors": ["x"]},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": "y ~ x", "steps": steps}],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode, "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 50},
}
LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    data_path = tmp_path / "panel.csv"
    _panel().to_csv(data_path, index=False)
    execute_workflow_sync(
        str(data_path), _config("nested", [], [FOREST, LINEAR]), results_dir, NESTED_JOB
    )
    lag_steps = [
        {"type": "step_lag", "params": {"lags": [1, 2]}, "columns": {"all_of": ["x"]}},
        {"type": "step_naomit", "params": {}, "columns": {}},
    ]
    execute_workflow_sync(
        str(data_path), _config("standard", lag_steps, [FOREST]), results_dir, LAG_JOB
    )
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    whatif_mod._fitted_wf_cache.clear()
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    whatif_mod._fitted_wf_cache.clear()
    results_mod._results_cache.clear()


def _fits(job: str) -> dict:
    return joblib.load(settings.RESULTS_DIR / f"{job}_fitted.pkl")


def _wf_id(job: str, model_type: str) -> str:
    return next(k for k in _fits(job) if "__" not in k and k.endswith(model_type))


def test_shap_for_one_group_explains_that_group_with_its_own_model(client):
    fits = _fits(NESTED_JOB)
    wf_id = _wf_id(NESTED_JOB, "rand_forest")
    # The bare key holds one group's fit, which is what used to be explained.
    assert any(fits[wf_id] is fits[f"{wf_id}__{g}"] for g in LEVELS)

    response = client.post(
        "/api/interpret/shap/compute",
        json={"workflow_id": NESTED_JOB, "model_id": f"{wf_id} | rand_forest", "group": "High"},
    )
    assert response.status_code == 200, response.text
    assert response.json()["group"] == "High"

    stored = json.loads((settings.RESULTS_DIR / f"{NESTED_JOB}.json").read_text())
    rows = [r for r in stored["shap_values"] if r.get("wflow_id") == wf_id]
    assert rows
    assert {r["group"] for r in rows} == {"High"}
    # High sits near 1000 and Low near 10: High's own forest predicts ~1000.
    predictions = np.array([r["prediction"] for r in rows], dtype=float)
    assert predictions.min() > 500


def test_shap_on_a_nested_model_needs_a_group(client):
    wf_id = _wf_id(NESTED_JOB, "rand_forest")
    response = client.post(
        "/api/interpret/shap/compute",
        json={"workflow_id": NESTED_JOB, "model_id": f"{wf_id} | rand_forest"},
    )
    assert response.status_code != 200
    stored = json.loads((settings.RESULTS_DIR / f"{NESTED_JOB}.json").read_text())
    assert not [r for r in stored.get("shap_values") or [] if r.get("wflow_id") == wf_id]


def test_whatif_on_a_nested_model_without_a_group_is_refused(client):
    wf_id = _wf_id(NESTED_JOB, "rand_forest")
    pooled = client.post(
        "/api/whatif/predict",
        json={
            "workflow_id": NESTED_JOB,
            "model_id": wf_id,
            "features": {"x": 0.0},
            "include_intervals": False,
        },
    )
    assert pooled.status_code == 422, pooled.text
    assert "fitted once per group" in pooled.json()["detail"]
    assert "High" in pooled.json()["detail"] and "Low" in pooled.json()["detail"]

    own = client.post(
        "/api/whatif/predict",
        json={
            "workflow_id": NESTED_JOB,
            "model_id": wf_id,
            "group_val": "High",
            "features": {"x": 0.0},
            "include_intervals": False,
        },
    )
    assert own.status_code == 200, own.text
    assert own.json()["prediction"] > 500

    optimise = client.post(
        "/api/optimize",
        json={
            "workflow_id": NESTED_JOB,
            "model_id": wf_id,
            "baseline": {"x": 0.0},
            "decision_vars": {"x": {"low": -1.0, "high": 1.0}},
            "objective": "maximize",
        },
    )
    assert optimise.status_code == 422, optimise.text
    assert "fitted once per group" in optimise.json()["detail"]


def test_whatif_features_without_a_group_name_the_group_they_describe(client):
    wf_id = _wf_id(NESTED_JOB, "rand_forest")
    response = client.get(f"/api/whatif/features/{NESTED_JOB}", params={"model_id": wf_id})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["group_val"] == "High"  # first group, sorted
    assert body["model_id"] == f"{wf_id}__High"
    assert set(body["available_groups"]) == set(LEVELS)


@pytest.mark.parametrize("kind", ["simple", "stack"])
def test_ensembles_of_nested_members_are_refused(client, kind):
    members = [_wf_id(NESTED_JOB, "rand_forest"), _wf_id(NESTED_JOB, "linear_reg")]
    response = client.post(
        "/api/stacks/ensemble",
        json={"workflow_id": NESTED_JOB, "model_ids": members, "kind": kind},
    )
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "fitted once per group" in detail and "'nested'" in detail


def test_shap_compute_bakes_a_lag_recipe(client):
    wf_id = _wf_id(LAG_JOB, "rand_forest")
    status = client.post(
        "/api/interpret/shap/status",
        json={"workflow_id": LAG_JOB, "model_id": wf_id},
    )
    assert status.json()["state"] == "computable", status.text

    response = client.post(
        "/api/interpret/shap/compute",
        json={"workflow_id": LAG_JOB, "model_id": wf_id},
    )
    assert response.status_code == 200, response.text

    stored = json.loads((settings.RESULTS_DIR / f"{LAG_JOB}.json").read_text())
    rows = [r for r in stored["shap_values"] if r.get("wflow_id") == wf_id]
    variables = {r["variable"] for r in rows}
    assert {"x_lag_1", "x_lag_2"} <= variables

    # Each explained row's prediction is the workflow's own prediction for that
    # test row, lags taken from the row's real predecessors.
    wf_fit = _fits(LAG_JOB)[wf_id]
    test = pd.read_parquet(settings.RESULTS_DIR / f"{LAG_JOB}_testdata.parquet")
    expected = wf_fit.predict(test)[".pred"].to_numpy(dtype=float)
    assert len(expected) == len(test)
    by_row = {
        (str(pd.Timestamp(d).date()), str(g)): p
        for d, g, p in zip(test["date"], test["site"], expected)
    }
    compared = 0
    for row in rows:
        key = (str(pd.Timestamp(row["date"]).date()), str(row["row_group"]))
        assert row["prediction"] == pytest.approx(by_row[key], rel=1e-6)
        compared += 1
    assert compared == len(rows)
