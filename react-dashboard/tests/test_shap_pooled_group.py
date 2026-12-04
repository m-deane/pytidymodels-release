"""SHAP for a group of a global (pooled) fit.

A global fit is one model for every group: the executor explains it once on
a sample of every group's test rows and stores the rows without a group.
Selecting a country in Model Details must show that country's explained rows
of the pooled model (flagged ``pooled``), not "No SHAP values found" and not
the other countries' rows. A nested fit keeps its own per-group rows.

The fixture rows are the first two explained observations of linear_reg /
sklearn fitted globally on the Algeria + Denmark rows of
``_md/__data/refinery_margins.csv`` (shap 0.48.0), as the run persisted them.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import interpret  # noqa: E402
from services import shap_availability  # noqa: E402

MODEL = "formula_1_linear_reg"
BASE = 324.4406148983559
# (observation_id, variable, shap_value, feature_value, prediction, date)
POOLED_ROWS = [
    (0, "brent", -7.489185758505672, 80.47, 170.05248000678034, "2018-10-01T00:00:00"),
    (0, "dubai", 9.262268229628834, 78.96, 170.05248000678034, "2018-10-01T00:00:00"),
    (0, "wti", -4.620495429195126, 70.75, 170.05248000678034, "2018-10-01T00:00:00"),
    (0, "brent_cracking_nw_europe", 23.867099450889533, 2.02, 170.05248000678034, "2018-10-01T00:00:00"),
    (0, "country[T.Denmark]", -175.4078213843931, 1.0, 170.05248000678034, "2018-10-01T00:00:00"),
    (1, "brent", 67.28537839258736, 65.17, 495.14080245056317, "2018-11-01T00:00:00"),
    (1, "dubai", -35.535334431482504, 65.11, 495.14080245056317, "2018-11-01T00:00:00"),
    (1, "wti", -25.038728949710816, 56.67, 495.14080245056317, "2018-11-01T00:00:00"),
    (1, "brent_cracking_nw_europe", -4.540210750074229, 6.03, 495.14080245056317, "2018-11-01T00:00:00"),
    (1, "country[T.Denmark]", 168.52908329088748, 0.0, 495.14080245056317, "2018-11-01T00:00:00"),
]


def _rows(group: str | None = None) -> list[dict]:
    rows = []
    for obs, variable, shap_value, feature_value, prediction, date in POOLED_ROWS:
        row = {
            "observation_id": obs,
            "variable": variable,
            "shap_value": shap_value,
            "abs_shap": abs(shap_value),
            "feature_value": feature_value,
            "base_value": BASE,
            "prediction": prediction,
            "model": "linear_reg",
            "date": date,
            "wflow_id": MODEL,
            "model_id": MODEL,
        }
        if group is not None:
            row["group"] = group
        rows.append(row)
    return rows


def _status() -> dict:
    return {"requested": True, "generated": True, "reason": None, "failures": {}}


# Outputs of the run: the panel groups the dummy columns can name.
RUN_OUTPUTS = [
    {"model_id": MODEL, "group": "Algeria", "split": "test"},
    {"model_id": MODEL, "group": "Denmark", "split": "test"},
]


def test_a_group_of_a_global_fit_gets_its_rows_of_the_pooled_model():
    # Observation 0 is a Denmark row (country[T.Denmark] = 1), observation 1 an
    # Algeria row (the base level: every country dummy is 0). The run saved
    # no row group, so the group is read from the dummy.
    results = {
        "shap_values": _rows(),
        "outputs": RUN_OUTPUTS,
        "metadata": {"shap_status": _status()},
    }
    algeria = interpret._extract_shap_data(results, model_id=MODEL, group="Algeria")
    assert algeria["pooled"] is True
    assert algeria["pooled_scope"] == "group"
    assert sorted(algeria["obs_shap"]) == [1]
    assert algeria["obs_shap"][1]["country[T.Denmark]"] == pytest.approx(168.52908329088748)
    assert algeria["dates"] == {1: "2018-11-01T00:00:00"}

    denmark = interpret._extract_shap_data(results, model_id=MODEL, group="Denmark")
    assert denmark["pooled_scope"] == "group"
    assert sorted(denmark["obs_shap"]) == [0]
    assert denmark["predictions"] == {0: pytest.approx(170.05248000678034)}


def test_the_recorded_row_group_selects_the_rows():
    rows = _rows()
    for row in rows:
        row[shap_availability.ROW_GROUP_FIELD] = (
            "Denmark" if row["observation_id"] == 0 else "Algeria"
        )
    results = {"shap_values": rows, "metadata": {"shap_status": _status()}}
    info = interpret._extract_shap_data(results, model_id=MODEL, group="Denmark")
    assert info["pooled"] is True
    assert info["pooled_scope"] == "group"
    assert sorted(info["obs_shap"]) == [0]

    with pytest.raises(HTTPException) as caught:
        interpret._extract_shap_data(results, model_id=MODEL, group="Germany")
    assert caught.value.status_code == 404
    assert "random sample of 2 test rows across all groups" in str(caught.value.detail)


def test_unidentifiable_rows_stay_pooled_over_all_groups():
    # The base level cannot be told apart without the run's groups, so the
    # pooled rows of every group are returned and say so.
    results = {"shap_values": _rows(), "metadata": {"shap_status": _status()}}
    info = interpret._extract_shap_data(results, model_id=MODEL, group="Algeria")
    assert info["pooled"] is True
    assert info["pooled_scope"] == "all_groups"
    assert sorted(info["obs_shap"]) == [0, 1]


def test_the_pooled_entry_is_not_flagged():
    results = {"shap_values": _rows(), "metadata": {"shap_status": _status()}}
    info = interpret._extract_shap_data(results, model_id=MODEL, group=None)
    assert info["pooled"] is False
    assert sorted(info["obs_shap"]) == [0, 1]


def test_a_nested_group_keeps_its_own_rows_and_never_borrows():
    rows = _rows("Algeria")
    results = {"shap_values": rows, "metadata": {"shap_status": _status()}}
    info = interpret._extract_shap_data(results, model_id=MODEL, group="Algeria")
    assert info["pooled"] is False

    with pytest.raises(HTTPException) as caught:
        interpret._extract_shap_data(results, model_id=MODEL, group="Denmark")
    detail = str(caught.value.detail)
    assert caught.value.status_code == 404
    assert "SHAP values were saved for groups ['Algeria']" in detail
    assert f"at most {shap_availability.NESTED_SHAP_MAX_GROUPS} groups" in detail
    assert "pure time series" not in detail


def test_a_failure_of_another_group_is_not_reported_for_this_group():
    results = {
        "shap_values": _rows("Algeria"),
        "metadata": {
            "shap_status": {
                **_status(),
                "failures": {f"{MODEL}/Denmark": "explainer raised on Denmark"},
            }
        },
    }
    with pytest.raises(HTTPException) as caught:
        interpret._extract_shap_data(results, model_id=MODEL, group="Denmark")
    assert "SHAP failed for this model: explainer raised on Denmark" in str(caught.value.detail)
    assert shap_availability.failure_for_model(results, MODEL, "Norway") is None


def test_temporal_orders_the_explained_rows_by_their_own_dates(tmp_path, monkeypatch):
    from config import settings

    job_id = "3f7d0a52-6b8e-4c1a-9e25-0d4b6c7a8e91"
    rows = list(reversed(_rows()))
    for row in rows:  # observation 0 is the later month here
        row["observation_id"] = 1 - row["observation_id"]
    payload = {"shap_values": rows, "outputs": [], "metadata": {"shap_status": _status()}}
    (tmp_path / f"{job_id}.json").write_text(json.dumps(payload))
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)

    request = interpret.ShapRequest(workflow_id=job_id, model_id=MODEL)
    temporal = asyncio.run(interpret.get_shap_temporal(request))
    assert temporal.timestamps == ["2018-10-01T00:00:00", "2018-11-01T00:00:00"]
    assert temporal.predictions == pytest.approx([170.05248000678034, 495.14080245056317])
    assert temporal.pooled is False

    # Denmark is explained by its own row of the pooled model only.
    request = interpret.ShapRequest(workflow_id=job_id, model_id=MODEL, group="Denmark")
    temporal = asyncio.run(interpret.get_shap_temporal(request))
    assert temporal.timestamps == ["2018-10-01T00:00:00"]
    assert temporal.pooled is True

    observations = asyncio.run(interpret.get_shap_observations(request))
    assert [(o.observation_id, o.date) for o in observations.observations] == [
        (1, "2018-10-01T00:00:00")
    ]
    waterfall = asyncio.run(
        interpret.get_shap_waterfall(
            interpret.ForceRequest(
                workflow_id=job_id, observation_index=1, model_id=MODEL, group="Denmark"
            )
        )
    )
    assert waterfall.prediction == pytest.approx(170.05248000678034)
    assert waterfall.pooled is True


def test_real_global_run_serves_pooled_shap_for_each_country(tmp_path, monkeypatch):
    pytest.importorskip("shap")
    from api.routes import results as results_routes
    from config import settings
    from services.workflow_executor import WorkflowExecutor

    data = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv")
    frame = data[data["country"].isin(["Algeria", "Denmark"])].reset_index(drop=True)
    path = tmp_path / "refinery.csv"
    frame.to_csv(path, index=False)
    predictors = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
    config = {
        "column_roles": {
            "target": "refinery_kbd",
            "date": "date",
            "group": "country",
            "predictors": predictors,
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(predictors), "steps": []}
        ],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "global", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": True, "random_seed": 1},
    }
    job_id = "6c1e9b07-2d3a-4f58-8b14-7e0a9c2d5f63"
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    executor.save_results(executor.execute(), job_id)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    results_routes._results_cache.pop(job_id, None)

    pooled = asyncio.run(
        interpret.get_shap_observations(interpret.ShapRequest(workflow_id=job_id, model_id=MODEL))
    )
    n_explained = 0
    for country in ("Algeria", "Denmark"):
        request = interpret.ShapRequest(workflow_id=job_id, model_id=MODEL, group=country)
        summary = asyncio.run(interpret.get_shap_summary(request))
        assert summary.pooled is True
        assert summary.pooled_scope == "group"
        assert "country[T.Denmark]" in summary.feature_names
        values =asyncio.run(results_routes.get_shap_values(job_id, MODEL, group=country))
        assert len(values.values) == len(summary.values) > 0

        observations = asyncio.run(interpret.get_shap_observations(request))
        dates = [o.date for o in observations.observations]
        assert len(dates) == len(set(dates)) == len(summary.values)
        n_explained += len(dates)

        # Every explained row is this country's: the dummy is 1 only for Denmark.
        dummy_values = set()
        for o in observations.observations:
            waterfall = asyncio.run(
                interpret.get_shap_waterfall(
                    interpret.ForceRequest(
                        workflow_id=job_id,
                        observation_index=o.observation_id,
                        model_id=MODEL,
                        group=country,
                    )
                )
            )
            assert waterfall.pooled is True
            dummy_values.add(waterfall.feature_values[waterfall.features.index("country[T.Denmark]")])
        assert dummy_values == ({1.0} if country == "Denmark" else {0.0})

        temporal = asyncio.run(interpret.get_shap_temporal(request))
        assert len(temporal.timestamps) == len(set(temporal.timestamps)) == len(dates)
    assert n_explained == len(pooled.observations)
    results_routes._results_cache.pop(job_id, None)


def test_real_nested_run_explains_a_group_past_the_run_cap(tmp_path, monkeypatch):
    """A nested run explains its first groups while it runs; a later group is
    explained when first asked for, from the persisted fit and test data."""
    pytest.importorskip("shap")
    from api.routes import results as results_routes
    from config import settings
    from services.workflow_executor import execute_workflow_sync

    countries = ["Algeria", "Denmark", "Germany", "Italy"]
    data = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv")
    frame = data[data["country"].isin(countries)].reset_index(drop=True)
    path = tmp_path / "refinery.csv"
    frame.to_csv(path, index=False)
    predictors = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
    config = {
        "column_roles": {
            "target": "refinery_kbd",
            "date": "date",
            "group": "country",
            "predictors": predictors,
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(predictors), "steps": []}
        ],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "nested", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": True, "random_seed": 1},
    }
    job_id = "8a2f4c61-0d3b-4e7a-9c15-3b6e8f1d2a47"
    # The server's entry point: saves the results, the fitted workflows and
    # the test data the on-demand explanation reads.
    execute_workflow_sync(str(path), config, tmp_path, job_id)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    results_routes._results_cache.pop(job_id, None)

    saved = json.loads((tmp_path / f"{job_id}.json").read_text())
    explained = {r["group"] for r in saved["shap_values"]}
    assert len(explained) == shap_availability.NESTED_SHAP_MAX_GROUPS
    later = next(c for c in countries if c not in explained)
    model_id = saved["shap_values"][0]["model_id"]

    request = interpret.ShapRequest(workflow_id=job_id, model_id=model_id, group=later)
    summary = asyncio.run(interpret.get_shap_summary(request))
    assert summary.pooled is False
    assert set(summary.feature_names) == set(predictors)
    observations = asyncio.run(interpret.get_shap_observations(request)).observations
    assert len(observations) == len(summary.values) > 0
    test_dates = set(
        pd.to_datetime(frame.loc[frame["country"] == later, "date"]).dt.strftime("%Y-%m-%d")
    )
    assert {o.date[:10] for o in observations} <= test_dates
    waterfall = asyncio.run(
        interpret.get_shap_waterfall(
            interpret.ForceRequest(
                workflow_id=job_id,
                observation_index=observations[0].observation_id,
                model_id=model_id,
                group=later,
            )
        )
    )
    assert waterfall.prediction == pytest.approx(
        waterfall.base_value + sum(waterfall.values), rel=1e-6
    )
    results_routes._results_cache.pop(job_id, None)
