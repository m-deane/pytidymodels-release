"""Backtest: the request names the workflow, and stored backtests are listed per run.

A backtest on a run with several models used to refit the run's first
workflow whatever the user was looking at, and nothing said which one. The
request now takes ``wflow_id`` (one of the run's fitted workflows), and the
status, results and list routes name the workflow that was scored.

``GET /api/backtest/list?workflow_id=`` returns the backtests stored for one
run, newest first, so the Backtest tab can reload the last one after the page
or the server restarts.

Real fits on the GDIST synthetic as-of table (two models: linear regression
and a random forest).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import joblib
import pytest
from fastapi import HTTPException

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "acceptance_evo_notes_2026_11"))

import test_compare_backtest_gdist as gdist  # noqa: E402

from services.workflow_executor import execute_workflow_sync  # noqa: E402

JOB_ID = "5d2b8c1e-7a4f-4c3b-9e6d-0f1a2b3c4d5e"


@pytest.fixture(scope="module")
def two_model_job(tmp_path_factory):
    upload_dir = tmp_path_factory.mktemp("uploads")
    results_dir = tmp_path_factory.mktemp("results")
    table = gdist._gdist_vintage_table()
    data_path = upload_dir / f"{gdist.FILE_ID}.csv"
    table.to_csv(data_path, index=False)
    config = {
        "column_roles": {"target": gdist.TARGET, "date": "date", "predictors": gdist.FEATURES},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {
                "name": "base",
                "formula": f"{gdist.TARGET} ~ {' + '.join(gdist.FEATURES)}",
                "steps": [],
            }
        ],
        "models": [
            {"name": "Linear", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
            {
                "name": "Forest",
                "model_type": "rand_forest",
                "engine": "sklearn",
                "params": {"trees": 20},
            },
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        "as_of": gdist.AS_OF,
    }
    execute_workflow_sync(str(data_path), config, results_dir, JOB_ID)
    keys = list(joblib.load(results_dir / f"{JOB_ID}_fitted.pkl"))
    assert len(keys) == 2, keys
    return upload_dir, results_dir, keys


@pytest.fixture
def routes(two_model_job, monkeypatch, tmp_path):
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings

    upload_dir, results_dir, keys = two_model_job
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(backtest_routes, "_BACKTEST_DIR", tmp_path)
    monkeypatch.setattr(backtest_routes, "_backtests", {})
    data_routes._data_cache.pop(gdist.FILE_ID, None)
    return backtest_routes, keys


def _request(wflow_id=None, horizon=3, n_vintages=6):
    body = gdist._tab_request(horizon=horizon, n_vintages=n_vintages)
    return body.model_copy(update={"workflow_id": JOB_ID, "wflow_id": wflow_id})


def test_the_named_workflow_is_the_one_backtested(routes):
    bt, keys = routes
    second = asyncio.run(bt.run_backtest(_request(wflow_id=keys[1])))
    assert second.status == "completed", second.error
    assert second.wflow_id == keys[1]

    metrics = asyncio.run(bt.get_backtest_results(second.backtest_id))
    assert metrics.wflow_id == keys[1]
    drift = asyncio.run(bt.get_drift_analysis(second.backtest_id))
    assert {row["wflow_id"] for row in drift.vintage_drift} == {keys[1]}

    first = asyncio.run(bt.run_backtest(_request(wflow_id=keys[0])))
    first_metrics = asyncio.run(bt.get_backtest_results(first.backtest_id))
    assert first_metrics.wflow_id == keys[0]
    # Two different models: the scores are not the same numbers.
    assert first_metrics.average_metrics["rmse"] != pytest.approx(metrics.average_metrics["rmse"])


def test_no_workflow_named_keeps_the_first_and_says_which(routes):
    bt, keys = routes
    run = asyncio.run(bt.run_backtest(_request()))
    assert run.status == "completed", run.error
    assert run.wflow_id == keys[0]
    assert asyncio.run(bt.get_backtest_status(run.backtest_id)).wflow_id == keys[0]


@pytest.mark.parametrize("bad", ["not_a_model", "../../etc/passwd", "x" * 5000])
def test_an_unknown_workflow_is_refused_in_plain_words(routes, bad):
    bt, _keys = routes
    with pytest.raises(HTTPException) as refused:
        asyncio.run(bt.run_backtest(_request(wflow_id=bad)))
    assert refused.value.status_code == 404
    detail = str(refused.value.detail)
    assert "not one of this run's fitted models" in detail
    assert bad not in detail and "Traceback" not in detail
    # A refused request leaves no stored backtest behind.
    assert bt._list_backtests_blocking(JOB_ID, 50) == []


def test_list_returns_this_runs_backtests_newest_first_and_survives_a_restart(routes):
    bt, keys = routes
    older = asyncio.run(bt.run_backtest(_request(wflow_id=keys[0])))
    newer = asyncio.run(bt.run_backtest(_request(wflow_id=keys[1], n_vintages=4)))

    rows = asyncio.run(bt.list_backtests(workflow_id=JOB_ID, limit=50))
    assert [r["backtest_id"] for r in rows] == [newer.backtest_id, older.backtest_id]
    assert [r["wflow_id"] for r in rows] == [keys[1], keys[0]]
    assert rows[0]["workflow_id"] == JOB_ID
    assert rows[0]["vintage_cv_config"]["slice_limit"] == 4
    assert rows[0]["vintage_cv_config"]["vintage_col"] == "as_of_date"
    assert all(r["status"] == "completed" for r in rows)

    # Another run has none of them; the limit bounds the answer.
    assert asyncio.run(bt.list_backtests(workflow_id="another-job", limit=50)) == []
    assert len(asyncio.run(bt.list_backtests(workflow_id=JOB_ID, limit=1))) == 1

    # A restarted server has an empty memory store and reads the files.
    bt._backtests.clear()
    again = asyncio.run(bt.list_backtests(workflow_id=JOB_ID, limit=50))
    assert [r["backtest_id"] for r in again] == [newer.backtest_id, older.backtest_id]
    assert again[0]["wflow_id"] == keys[1]
    reloaded = asyncio.run(bt.get_backtest_results(newer.backtest_id))
    assert reloaded.wflow_id == keys[1]
    assert reloaded.fold_metrics


def test_list_refuses_an_unsafe_run_id_and_an_out_of_range_limit(routes):
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    assert client.get("/api/backtest/list", params={"workflow_id": "../x"}).status_code in (
        400,
        422,
    )
    assert client.get("/api/backtest/list", params={"limit": 0}).status_code == 422
    assert client.get("/api/backtest/list", params={"limit": 100000}).status_code == 422
    assert client.get("/api/backtest/list").status_code == 200
