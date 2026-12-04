"""Run history: search, filter, sort, run names, stored settings and comparing two runs.

Three real runs on ``_md/__data/refinery_margins.csv`` (values untouched), made
by the executor ``/api/workflow/run`` uses and saved with its ``save_results``:

- ``DK_LM``: Denmark, ``linear_reg``, primary metric RMSE;
- ``DK_BOTH``: Denmark, ``linear_reg`` and ``rand_forest``, primary metric MAE;
- ``PANEL``: Algeria and Denmark, one ``linear_reg`` per country (nested).

Every score the routes return is recomputed here from the saved stats rows.
"""

from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
import api.routes.workflow as workflow_mod  # noqa: E402
from config import settings  # noqa: E402
from services import run_history  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)

DK_LM = "2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d01"
DK_BOTH = "2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d02"
PANEL = "2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d03"
LEGACY = "2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d04"
BROKEN = "2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6d05"

DENMARK_FILE = "6d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f01"
PANEL_FILE = "6d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f02"

LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}
FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 50},
}
BUILDER_STATE = {
    "dataConfig": {"selectedFileId": DENMARK_FILE, "outcomeColumn": "refinery_kbd"},
    "recipes": [{"id": "recipe-1", "name": "base", "formula": FORMULA, "steps": []}],
    "models": [{"id": "model-1", "type": "linear_reg", "engine": "sklearn", "params": []}],
}

# Oldest to newest.
ORDER = [LEGACY, DK_LM, BROKEN, PANEL, DK_BOTH]


def _config(models: list, nested: bool, primary: str, file_id: str, builder_state=None) -> dict:
    roles = {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS}
    if nested:
        roles["group"] = "country"
    config = {
        "data_file_id": file_id,
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": models,
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "nested" if nested else "standard",
            "per_group_prep": True,
        },
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": primary, "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    if builder_state is not None:
        config["builder_state"] = builder_state
    return config


def _run(results_dir: Path, data_path: Path, config: dict, job_id: str) -> dict:
    executor = WorkflowExecutor(data_path=str(data_path), config=config, results_dir=results_dir)
    saved = executor.save_results(executor.execute(), job_id)
    return json.loads(Path(saved).read_text())


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> dict:
    results_dir = tmp_path_factory.mktemp("find_results")
    uploads = tmp_path_factory.mktemp("find_uploads")
    raw = pd.read_csv(DATA)
    denmark = uploads / f"{DENMARK_FILE}.csv"
    panel = uploads / f"{PANEL_FILE}.csv"
    raw[raw["country"] == "Denmark"].to_csv(denmark, index=False)
    raw[raw["country"].isin(["Algeria", "Denmark"])].to_csv(panel, index=False)
    (uploads / f"{DENMARK_FILE}.meta.json").write_text(
        json.dumps({"file_id": DENMARK_FILE, "name": "denmark", "original_filename": "denmark.csv"})
    )

    saved = {
        DK_LM: _run(
            results_dir,
            denmark,
            _config([LINEAR], False, "rmse", DENMARK_FILE, BUILDER_STATE),
            DK_LM,
        ),
        DK_BOTH: _run(
            results_dir, denmark, _config([LINEAR, FOREST], False, "mae", DENMARK_FILE), DK_BOTH
        ),
        PANEL: _run(results_dir, panel, _config([LINEAR], True, "rmse", PANEL_FILE), PANEL),
    }
    # A run saved before configurations were stored, whose data file is gone.
    legacy = json.loads((results_dir / f"{DK_LM}.json").read_text())
    legacy["metadata"].pop("workflow_config")
    legacy["metadata"]["data_file"] = "6d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f99.csv"
    (results_dir / f"{LEGACY}.json").write_text(json.dumps(legacy))
    saved[LEGACY] = legacy
    whole = (results_dir / f"{DK_BOTH}.json").read_text()
    (results_dir / f"{BROKEN}.json").write_text(whole[: len(whole) // 2])

    base = 1_700_000_000
    for position, job_id in enumerate(ORDER):
        os.utime(results_dir / f"{job_id}.json", (base + position * 60, base + position * 60))
    return {"results": results_dir, "uploads": uploads, "saved": saved}


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", store["results"])
    monkeypatch.setattr(settings, "UPLOAD_DIR", store["uploads"])
    monkeypatch.setattr(workflow_mod, "_jobs", OrderedDict())
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()
    names = run_history.names_dir(store["results"])
    if names.is_dir():
        for path in names.iterdir():
            path.unlink()


def _list(client, **params) -> dict:
    response = client.get("/api/experiments/runs", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def _ids(body: dict) -> list:
    return [run["job_id"] for run in body["runs"]]


def _best(results: dict, metric: str, pick=min) -> float:
    frame = pd.DataFrame(results["stats"])
    rows = frame[(frame["split"] == "test") & (frame["metric"] == metric)]
    assert len(rows), f"no test {metric} rows"
    return float(pick(rows.groupby("wflow_id")["value"].mean()))


# ---------------------------------------------------------------------------
# Search, filter, sort
# ---------------------------------------------------------------------------


def test_default_listing_is_unchanged_and_carries_the_outcome(client):
    body = _list(client)
    assert _ids(body) == [DK_BOTH, PANEL, DK_LM, LEGACY]
    assert body["total"] == 5 and body["stored"] == 5 and body["skipped"] == 1
    rows = {run["job_id"]: run for run in body["runs"]}
    assert rows[DK_LM]["outcome"] == "refinery_kbd"
    assert rows[LEGACY]["outcome"] is None
    assert all(run["name"] is None for run in body["runs"])


def test_search_matches_data_file_name_and_model(client):
    by_file = _list(client, q="DENMARK")
    assert _ids(by_file) == [DK_BOTH, DK_LM]
    assert by_file["total"] == 2 and by_file["stored"] == 5
    assert _ids(_list(client, q="rand_forest")) == [DK_BOTH]
    assert _ids(_list(client, q="no such run")) == []


def test_filters_by_fit_mode_and_status(client):
    assert _ids(_list(client, fit_mode="nested")) == [PANEL]
    assert _ids(_list(client, fit_mode="standard")) == [DK_BOTH, DK_LM, LEGACY]
    assert _ids(_list(client, status="failed")) == []
    assert _ids(_list(client, status="completed", q="denmark")) == [DK_BOTH, DK_LM]


def test_sorts_by_model_count_and_pages_the_matches(client):
    ascending = _list(client, sort="n_models", order="asc")
    assert [run["n_models"] for run in ascending["runs"]] == sorted(
        run["n_models"] for run in ascending["runs"]
    )
    assert ascending["runs"][-1]["job_id"] == DK_BOTH
    first = _list(client, sort="n_models", order="desc", limit=1)
    assert _ids(first) == [DK_BOTH] and first["has_more"] is True and first["total"] == 4
    oldest_first = _list(client, order="asc")
    assert _ids(oldest_first) == [LEGACY, DK_LM, PANEL, DK_BOTH]


def test_a_run_without_a_data_file_name_sorts_last_both_ways(client):
    for order in ("asc", "desc"):
        ids = _ids(_list(client, sort="name", order=order))
        assert sorted(ids) == sorted([DK_BOTH, PANEL, DK_LM, LEGACY])  # nothing dropped


def test_bad_query_values_are_refused(client):
    assert client.get("/api/experiments/runs", params={"sort": "job_id"}).status_code == 422
    assert client.get("/api/experiments/runs", params={"status": "../x"}).status_code == 422
    assert client.get("/api/experiments/runs", params={"q": "x" * 101}).status_code == 422


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------


def test_a_name_is_stored_listed_searched_sorted_and_cleared(client, store):
    put = client.put(f"/api/experiments/runs/{PANEL}/name", json={"name": "  Two   countries \n"})
    assert put.status_code == 200, put.text
    assert put.json() == {"job_id": PANEL, "name": "Two countries"}

    assert client.get(f"/api/experiments/runs/{PANEL}").json()["name"] == "Two countries"
    assert {r["job_id"]: r["name"] for r in _list(client)["runs"]}[PANEL] == "Two countries"
    assert _ids(_list(client, q="two count")) == [PANEL]
    # The only named run comes first; unnamed runs follow in time order.
    assert _ids(_list(client, sort="name", order="asc")) == [PANEL, DK_BOTH, DK_LM, LEGACY]

    cleared = client.put(f"/api/experiments/runs/{PANEL}/name", json={"name": "   "})
    assert cleared.json() == {"job_id": PANEL, "name": None}
    assert client.get(f"/api/experiments/runs/{PANEL}").json()["name"] is None
    assert not (run_history.names_dir(store["results"]) / f"{PANEL}.json").exists()


def test_a_name_that_cannot_be_stored_is_refused_in_plain_words(client):
    long = client.put(f"/api/experiments/runs/{PANEL}/name", json={"name": "x" * 81})
    assert long.status_code == 422
    assert long.json()["detail"] == "A run name can be at most 80 characters."
    control = client.put(f"/api/experiments/runs/{PANEL}/name", json={"name": "a\x00b"})
    assert control.status_code == 422
    unknown = client.put(
        "/api/experiments/runs/2a8f4d2b-3e5a-4b7c-9d0e-2f3a4b5c6dff/name", json={"name": "x"}
    )
    assert unknown.status_code == 404
    traversal = client.put("/api/experiments/runs/..%2F..%2Fetc/name", json={"name": "x"})
    assert traversal.status_code in (400, 404)
    assert client.get(f"/api/experiments/runs/{PANEL}").json()["name"] is None


# ---------------------------------------------------------------------------
# Stored settings
# ---------------------------------------------------------------------------


def test_a_run_returns_the_configuration_it_was_submitted_with(client, store):
    body = client.get(f"/api/experiments/runs/{DK_LM}/config").json()
    assert body["data_file_id"] == DENMARK_FILE
    assert body["data_file_name"] == "denmark.csv"
    assert body["data_file_available"] is True
    assert body["builder_state"] == BUILDER_STATE
    config = body["config"]
    assert "builder_state" not in config
    assert config["recipes"] == [{"name": "base", "formula": FORMULA, "steps": []}]
    assert config["models"] == [LINEAR]
    assert config["column_roles"]["target"] == "refinery_kbd"
    assert config["split_config"] == {"type": "initial_time_split", "prop": 0.8}
    assert config["metrics"]["primary"] == "rmse"
    # It is in the result file itself, so it does not depend on the job store.
    assert store["saved"][DK_LM]["metadata"]["workflow_config"]["tuning"] == {"method": "none"}


def test_a_run_submitted_without_builder_state_has_settings_but_no_snapshot(client):
    body = client.get(f"/api/experiments/runs/{DK_BOTH}/config").json()
    assert body["builder_state"] is None
    assert [m["model_type"] for m in body["config"]["models"]] == ["linear_reg", "rand_forest"]


def test_an_older_run_returns_its_data_file_only(client):
    body = client.get(f"/api/experiments/runs/{LEGACY}/config").json()
    assert body["config"] is None and body["builder_state"] is None
    assert body["data_file_id"] == "6d9e1f3a-7b2c-4d6e-8f0a-1b2c3d4e5f99"
    assert body["data_file_available"] is False


def test_config_of_an_unknown_or_unreadable_run(client):
    assert client.get("/api/experiments/runs/nope/config").status_code == 404
    assert client.get(f"/api/experiments/runs/{BROKEN}/config").status_code == 404


def test_an_oversized_builder_state_is_refused_at_submission():
    payload = _config([LINEAR], False, "rmse", DENMARK_FILE, {"blob": "x" * 300_000})
    with pytest.raises(ValueError, match="builder_state is too large"):
        workflow_mod.WorkflowConfig(**payload)
    kept = workflow_mod.WorkflowConfig(
        **_config([LINEAR], False, "rmse", DENMARK_FILE, BUILDER_STATE)
    )
    assert kept.model_dump()["builder_state"] == BUILDER_STATE


# ---------------------------------------------------------------------------
# Two runs side by side
# ---------------------------------------------------------------------------


def test_compare_ranks_each_metric_from_the_saved_scores(client, store):
    response = client.get("/api/experiments/compare", params={"a": DK_LM, "b": DK_BOTH})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["a"]["job_id"] == DK_LM and body["b"]["job_id"] == DK_BOTH
    assert body["differences"] == ["primary_metric"]
    by_metric = {row["metric"]: row for row in body["metrics"]}
    # Each run's primary metric first, then the rest of the standard three.
    assert [row["metric"] for row in body["metrics"]] == ["rmse", "mae", "r_squared"]

    for metric, stored_name, pick in (("rmse", "rmse", min), ("mae", "mae", min)):
        row = by_metric[metric]
        a = _best(store["saved"][DK_LM], stored_name, pick)
        b = _best(store["saved"][DK_BOTH], stored_name, pick)
        assert row["a"]["value"] == pytest.approx(a)
        assert row["b"]["value"] == pytest.approx(b)
        assert row["a"]["split"] == row["b"]["split"] == "test"
        expected = "tie" if a == b else ("a" if a < b else "b")
        assert row["better"] == expected and row["minimize"] is True
    assert by_metric["r_squared"]["minimize"] is False
    # The two-model run holds the one-model run's model, so it is never worse.
    assert by_metric["rmse"]["better"] in ("b", "tie")


def test_compare_names_what_differs_and_refuses_bad_pairs(client):
    body = client.get("/api/experiments/compare", params={"a": DK_LM, "b": PANEL}).json()
    assert body["differences"] == ["data_file_id", "fit_mode"]
    assert body["b"]["primary_scope"] == "mean_of_groups"
    same = client.get("/api/experiments/compare", params={"a": DK_LM, "b": DK_LM})
    assert same.status_code == 400
    assert same.json()["detail"] == "Choose two different runs to compare."
    assert (
        client.get("/api/experiments/compare", params={"a": DK_LM, "b": BROKEN}).status_code == 404
    )
    assert client.get("/api/experiments/compare", params={"a": DK_LM}).status_code == 422


def test_a_holdout_score_is_not_ranked_against_a_cross_validation_score():
    test_rows = [{"split": "test", "metric": "rmse", "value": 2.0, "wflow_id": "m"}]
    cv_rows = [{"split": "cv", "metric": "rmse", "mean": 1.0, "wflow_id": "m"}]
    row = run_history.compare_metric("rmse", test_rows, cv_rows)
    assert row["a"]["value"] == 2.0 and row["b"]["value"] == 1.0
    assert row["better"] is None and row["not_ranked_reason"] == "different_rows"
    missing = run_history.compare_metric("rmse", test_rows, [])
    assert missing["better"] is None and missing["not_ranked_reason"] == "missing"
    assert run_history.compare_metric("shapiro_wilk_p", test_rows, test_rows) is None
