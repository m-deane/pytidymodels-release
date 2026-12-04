"""FC1: "Generate forecast does not work -> columns not found in data at run time".

The Forecast tab posts ``/api/forecast/generate`` with a horizon and no future
rows unless the user picks a "Future predictors (CSV)" file. For a model with
exogenous predictors that request cannot be answered, and the route has a
preflight (``_raise_if_exog_missing``) meant to return a 422 that says so and
names the predictors. The preflight reads ``wf_fit.predictors``, which a
``WorkflowFit`` does not have, so it never fires: the library error reaches the
user instead, e.g. ``Column(s) [...] not found in data at bake time ... Pass
apply_at_inference=False to step_lag()`` or ``Required base columns missing
from new_data``.

Each run below goes through ``execute_workflow_sync`` (the function the
``/api/workflow/run`` route calls), which persists the fitted pickle the
forecast route loads. Data: ``_md/__data/preem.csv`` (57-row monthly series,
values untouched). The last 12 rows are held back from training and later
posted as the real future predictor rows.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import forecast as forecast_route  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

DATA = REPO / "_md" / "__data" / "preem.csv"
PREDICTORS = [
    "mean_med_diesel_crack_input1_trade_month_lag2",
    "mean_nwe_hsfo_crack_trade_month_lag1",
    "mean_nwe_lsfo_crack_trade_month",
    "mean_sing_vlsfo_crack_trade_month_lag3",
    "new_sweet_sr_margin",
]
FORMULA = "target ~ " + " + ".join(PREDICTORS)
HOLDOUT = 12
LIBRARY_WORDING = (
    "not found in data at bake time",
    "apply_at_inference",
    "Required base columns missing",
)


def _preem() -> pd.DataFrame:
    return pd.read_csv(DATA, encoding="utf-8-sig")


def _config(roles: dict, recipe: dict, model: dict) -> dict:
    """The payload shape the Workflow Builder sends for a single standard fit."""
    return {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [recipe],
        "models": [model],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "time_series_cv", "enabled": False, "initial": 30, "assess": 6},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


LINEAR = {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
EXOG_ROLES = {"target": "target", "date": "date", "predictors": PREDICTORS}


def _fit(tmp_path: Path, frame: pd.DataFrame, config: dict) -> str:
    """Run the dashboard executor and persist exactly what /workflow/run persists."""
    job_id = str(uuid.uuid4())
    csv = tmp_path / "preem_train.csv"
    frame.to_csv(csv, index=False)
    results = execute_workflow_sync(str(csv), config, tmp_path, job_id)
    assert results.get("status") in (None, "completed", "completed_with_errors"), results.get(
        "status"
    )
    assert (tmp_path / f"{job_id}_fitted.pkl").exists(), "executor did not persist a fitted pickle"
    return job_id


def _client(tmp_path: Path, monkeypatch) -> TestClient:
    monkeypatch.setattr(forecast_route.settings, "RESULTS_DIR", tmp_path)
    app = FastAPI()
    app.include_router(forecast_route.router, prefix="/api/forecast")
    return TestClient(app)


def _generate(client: TestClient, job_id: str, new_data=None):
    """The body ForecastPanel posts: horizon 12, frequency auto, the run's model id."""
    body = {
        "workflow_id": job_id,
        "horizon": HOLDOUT,
        "frequency": "auto",
        "model_id": "formula_1_linear_reg",
    }
    if new_data is not None:
        body["new_data"] = new_data
    return client.post("/api/forecast/generate", json=body)


def _assert_exog_remediation(response, model_id_hint: str) -> None:
    detail = str(response.json().get("detail", ""))
    assert response.status_code == 422, (
        f"{model_id_hint}: a horizon-only forecast of an exogenous-predictor model should be "
        f"refused with the exogenous-predictor guidance (422); got {response.status_code}: {detail}"
    )
    assert "exogenous" in detail.lower(), detail
    missing = [p for p in PREDICTORS if p not in detail]
    assert not missing, f"guidance does not name the predictors it needs: {missing}: {detail}"
    leaked = [w for w in LIBRARY_WORDING if w in detail]
    assert not leaked, f"library-internal wording reached the user: {leaked}: {detail}"


def test_formula_model_with_predictors_gets_exog_guidance_not_missing_columns(
    tmp_path, monkeypatch
):
    frame = _preem().iloc[:-HOLDOUT]
    recipe = {"name": "formula", "formula": FORMULA, "steps": []}
    job_id = _fit(tmp_path, frame, _config(EXOG_ROLES, recipe, LINEAR))

    response = _generate(_client(tmp_path, monkeypatch), job_id)

    _assert_exog_remediation(response, "formula linear_reg")


def test_lag_recipe_model_with_predictors_gets_exog_guidance_not_bake_error(
    tmp_path, monkeypatch
):
    frame = _preem().iloc[:-HOLDOUT]
    recipe = {
        "name": "rec",
        "formula": FORMULA,
        "steps": [
            {"type": "step_lag", "params": {"lags": [1, 2]}, "columns": {"all_of": PREDICTORS[:2]}},
            {"type": "step_naomit", "params": {}, "columns": {}},
            {
                "type": "step_normalize",
                "params": {},
                "columns": {"selector": "all_numeric_predictors"},
            },
        ],
    }
    job_id = _fit(tmp_path, frame, _config(EXOG_ROLES, recipe, LINEAR))
    client = _client(tmp_path, monkeypatch)

    # The pickle is keyed by the recipe workflow id; ForecastPanel sends that id.
    response = client.post(
        "/api/forecast/generate",
        json={
            "workflow_id": job_id,
            "horizon": HOLDOUT,
            "frequency": "auto",
            "model_id": "recipe_1_linear_reg",
        },
    )

    _assert_exog_remediation(response, "step_lag recipe linear_reg")


def test_supplied_future_predictors_still_forecast(tmp_path, monkeypatch):
    """Guard: the fix must not refuse a request that carries the future rows."""
    raw = _preem()
    frame = raw.iloc[:-HOLDOUT]
    future = raw.iloc[-HOLDOUT:][["date", *PREDICTORS]]
    recipe = {"name": "formula", "formula": FORMULA, "steps": []}
    job_id = _fit(tmp_path, frame, _config(EXOG_ROLES, recipe, LINEAR))

    response = _generate(
        _client(tmp_path, monkeypatch), job_id, new_data=future.to_dict(orient="records")
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["is_real"] is True
    assert len(body["predictions"]) == HOLDOUT
    assert body["dates"][0].startswith(str(future["date"].iloc[0]))


@pytest.mark.parametrize(
    "steps",
    [
        [
            {"type": "step_lag", "params": {"lags": [1, 2, 3]}, "columns": {"all_of": ["target"]}},
            {"type": "step_naomit", "params": {}, "columns": {}},
        ],
    ],
    ids=["target_lags"],
)
def test_models_without_exogenous_predictors_still_forecast_from_a_horizon(
    tmp_path, monkeypatch, steps
):
    """Guard: outcome lags need no future rows, so no exogenous refusal may fire."""
    frame = _preem()[["date", "target"]].iloc[:-HOLDOUT]
    roles = {"target": "target", "date": "date", "predictors": []}
    recipe = {"name": "ar", "formula": "target ~ .", "steps": steps}
    job_id = _fit(tmp_path, frame, _config(roles, recipe, LINEAR))
    client = _client(tmp_path, monkeypatch)

    response = client.post(
        "/api/forecast/generate",
        json={
            "workflow_id": job_id,
            "horizon": HOLDOUT,
            "frequency": "auto",
            "model_id": "recipe_1_linear_reg",
        },
    )

    assert response.status_code == 200, response.text
    assert len(response.json()["predictions"]) == HOLDOUT
