"""Backtest routes: strict formula check and work kept off the event loop.

Data: a small vintage table (48 monthly dates, two releases each, ``y`` a
linear function of ``x1`` plus noise) written to the upload folder, then
called through the real FastAPI app.

- ``POST /api/backtest/run`` takes ``workflow_config.formula`` from the
  request body. It must pass the strict ``py_hardhat`` validator, the one
  ``/api/workflow/run`` applies, before a fold is built: a refused formula is
  a 400 carrying the validator's message, and no backtest is recorded.
- The backtest routes block (file reads, pandas, model fits). They must run
  in a worker thread, so that another request is answered while a backtest is
  still running.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

FILE_ID = "8a4c2e60-1b3d-4f5a-9c7e-6d2b0f4a8c13"
COLUMNS = ["date", "as_of_date", "y", "x1"]
VINTAGE_CV = {
    "vintage_col": "as_of_date",
    "date_col": "date",
    "initial": "24 months",
    "assess": "6 months",
    "skip": "6 months",
    "vintage_selection": "latest",
    "slice_limit": 3,
}
# How long the running backtest waits for the other request to be answered.
# The wait ends as soon as that request is answered; the limit only bounds a
# failing run.
SERVED_WAIT_SECONDS = 15


def _vintage_table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2019-01-01", periods=48, freq="MS")
    x1 = rng.normal(10.0, 2.0, len(dates))
    y = 3.0 + 1.5 * x1 + rng.normal(0.0, 0.5, len(dates))
    first = pd.DataFrame(
        {"date": dates, "as_of_date": dates + pd.DateOffset(months=1), "y": y, "x1": x1}
    )
    second = first.assign(
        as_of_date=dates + pd.DateOffset(months=2),
        y=y + rng.normal(0.0, 0.05, len(dates)),
        x1=x1 + rng.normal(0.0, 0.05, len(dates)),
    )
    table = pd.concat([first, second], ignore_index=True)
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)[COLUMNS]


def _body(formula: str) -> dict:
    return {
        "data_file_id": FILE_ID,
        "workflow_config": {"model_type": "linear_reg", "engine": "sklearn", "formula": formula},
        "vintage_cv": VINTAGE_CV,
        "name": "formula guard",
    }


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """The real app, reading and writing under a temporary folder."""
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings
    from main import app

    upload_dir = tmp_path / "uploads"
    results_dir = tmp_path / "results"
    backtest_dir = results_dir / "backtests"
    for folder in (upload_dir, results_dir, backtest_dir):
        folder.mkdir(parents=True)
    _vintage_table().to_csv(upload_dir / f"{FILE_ID}.csv", index=False)

    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(backtest_routes, "_BACKTEST_DIR", backtest_dir)
    monkeypatch.setattr(backtest_routes, "_backtests", {})
    data_routes._data_cache.pop(FILE_ID, None)
    yield app, backtest_routes, backtest_dir
    data_routes._data_cache.pop(FILE_ID, None)


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ x1 + I(x1**2)",
        "y ~ x1 + I(x1 + 0*(2**3))",
        "y ~ x1.shift(1)",
        "y ~ x1 + not_a_column",
    ],
)
def test_run_refuses_a_formula_the_strict_validator_refuses(backend, formula):
    from py_hardhat.formula_safety import validate_formula

    app, routes, backtest_dir = backend
    with pytest.raises(ValueError) as refused:
        validate_formula(formula, COLUMNS)

    response = TestClient(app).post("/api/backtest/run", json=_body(formula))

    assert response.status_code == 400, response.text
    assert response.json()["detail"] == f"Invalid formula: {refused.value}"
    # Refused before anything was built, fitted or written.
    assert routes._backtests == {}
    assert list(backtest_dir.iterdir()) == []


def test_run_refuses_a_formula_that_is_not_text(backend):
    app, routes, backtest_dir = backend

    response = TestClient(app).post("/api/backtest/run", json=_body("y ~ x1") | _config(["y ~ x1"]))

    assert response.status_code == 400, response.text
    assert response.json()["detail"].startswith("Invalid formula:")
    assert routes._backtests == {}


def _config(formula) -> dict:
    return {
        "workflow_config": {"model_type": "linear_reg", "engine": "sklearn", "formula": formula}
    }


@pytest.mark.parametrize("formula", ["y ~ x1", "y ~ ."])
def test_run_still_accepts_a_plain_formula(backend, formula):
    app, routes, _ = backend
    client = TestClient(app)

    response = client.post("/api/backtest/run", json=_body(formula))

    assert response.status_code == 200, response.text
    run = response.json()
    assert run["status"] == "completed", run
    assert run["n_folds"] >= 2
    metrics = client.get(f"/api/backtest/results/{run['backtest_id']}").json()
    assert len(metrics["fold_metrics"]) == run["n_folds"]
    assert all(np.isfinite(fold["rmse"]) for fold in metrics["fold_metrics"])


def test_another_request_is_served_while_a_backtest_runs(backend, monkeypatch):
    """A health request sent during a backtest is answered before the backtest ends.

    The fold loop is the real ``_run_backtest_sync``. It is entered through a
    pass-through that notes its thread and then waits until the health request
    has been answered. If the fold loop ran on the event loop, the health
    request could not be answered during that wait.
    """
    app, routes, _ = backend
    real_run = routes._run_backtest_sync
    started = threading.Event()
    health_answered = threading.Event()
    seen: dict = {}

    def run_and_wait(**kwargs):
        seen["thread"] = threading.get_ident()
        started.set()
        seen["answered_during_run"] = health_answered.wait(timeout=SERVED_WAIT_SECONDS)
        return real_run(**kwargs)

    monkeypatch.setattr(routes, "_run_backtest_sync", run_and_wait)

    async def scenario():
        loop_thread = threading.get_ident()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            run_task = asyncio.create_task(client.post("/api/backtest/run", json=_body("y ~ x1")))
            deadline = time.monotonic() + 60
            while not started.is_set() and not run_task.done():
                assert time.monotonic() < deadline, "the backtest never started"
                await asyncio.sleep(0.01)
            health = await client.get("/health")
            still_running = not run_task.done()
            health_answered.set()
            run = await run_task
        return loop_thread, health, still_running, run

    loop_thread, health, still_running, run = asyncio.run(scenario())

    assert run.status_code == 200, run.text
    assert run.json()["status"] == "completed", run.json()
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert seen["answered_during_run"] is True
    assert still_running is True
    assert seen["thread"] != loop_thread


def test_the_other_backtest_routes_run_off_the_event_loop(backend, monkeypatch):
    """Preview, results, drift, plots, list and delete do their work in a worker thread.

    ``_period_arg`` is called by the preview and ``_load_backtest`` by the
    stored-backtest routes; ``_backtest_meta_path`` by delete. Each is
    entered through a pass-through that notes the calling thread.
    """
    app, routes, _ = backend
    threads: dict = {}

    def noting(label, real):
        def call(*args, **kwargs):
            threads.setdefault(label, set()).add(threading.get_ident())
            return real(*args, **kwargs)

        return call

    async def scenario():
        loop_thread = threading.get_ident()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            run = (await client.post("/api/backtest/run", json=_body("y ~ x1"))).json()
            assert run["status"] == "completed", run
            backtest_id = run["backtest_id"]

            monkeypatch.setattr(routes, "_period_arg", noting("preview", routes._period_arg))
            preview = await client.post(
                "/api/backtest/vintage-cv", params={"data_file_id": FILE_ID}, json=VINTAGE_CV
            )
            assert preview.status_code == 200, preview.text
            assert preview.json()["n_folds"] == run["n_folds"]

            real_load = routes._load_backtest
            for label, method, url in [
                ("results", "GET", f"/api/backtest/results/{backtest_id}"),
                ("drift", "GET", f"/api/backtest/drift-analysis/{backtest_id}"),
                ("plot", "GET", f"/api/backtest/visualize/{backtest_id}/accuracy_over_time"),
                ("delete", "DELETE", f"/api/backtest/delete/{backtest_id}"),
            ]:
                monkeypatch.setattr(routes, "_load_backtest", noting(label, real_load))
                response = await client.request(method, url)
                assert response.status_code == 200, (label, response.text)

            # The listing reads the cache; after the delete it holds the preview only.
            monkeypatch.setattr(routes, "_load_backtest", real_load)
            listing_thread: dict = {}

            class NotingCache(dict):
                def items(self):
                    listing_thread["thread"] = threading.get_ident()
                    return super().items()

            monkeypatch.setattr(routes, "_backtests", NotingCache(routes._backtests))
            listing = await client.get("/api/backtest/list")
            assert listing.status_code == 200, listing.text
            assert [row["type"] for row in listing.json()] == ["vintage_cv"]
            threads["list"] = {listing_thread["thread"]}
        return loop_thread

    loop_thread = asyncio.run(scenario())

    assert set(threads) == {"preview", "results", "drift", "plot", "delete", "list"}
    for label, used in threads.items():
        assert loop_thread not in used, f"{label} ran on the event loop"
