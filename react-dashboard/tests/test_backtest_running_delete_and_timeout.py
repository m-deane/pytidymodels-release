"""Backtests that outlive a request: delete while running, and the 504 path.

The backtest routes run their work in worker threads, so two things can now
happen while a backtest is still fitting:

- ``DELETE /api/backtest/delete/{id}`` arrives. It used to remove the entry
  the running thread was about to write to, and the run then ended in a 500.
  It is now a 409 that says the backtest is still running; the run finishes
  and can be deleted afterwards.
- The request timeout answers 504. The thread keeps going. The 504 now names
  the backtest (``backtest_id``, ``status_url``) and
  ``GET /api/backtest/status/{id}`` reports ``running``, then ``completed`` or
  ``failed``, so the result is not lost.

Data: a small vintage table (48 monthly dates, two releases each). The runs
are real: a random forest with enough trees that the folds take seconds,
through the real router, and for the timeout cases the real
``TimeoutMiddleware`` with a short limit.

The timeout cases speak ASGI to the app directly, the way a server does, and
note when the response is sent. An HTTP test client would not do: it hands the
response back only once the app call has returned, which is after the backtest
has finished, so "still running after the 504" could not be observed.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi import FastAPI  # noqa: E402

FILE_ID = "5b7d9f10-2c4e-4a6b-8d0f-1e3a5c7b9d24"
VINTAGE_CV = {
    "vintage_col": "as_of_date",
    "date_col": "date",
    "initial": "24 months",
    "assess": "6 months",
    "skip": "6 months",
    "vintage_selection": "latest",
    "slice_limit": 3,
}
# The folds of this forest take several seconds; the linear model, milliseconds.
SLOW_FOREST = {
    "model_type": "rand_forest",
    "engine": "sklearn",
    "formula": "y ~ x1",
    "params": {"trees": 4000},
}
LINEAR = {"model_type": "linear_reg", "engine": "sklearn", "formula": "y ~ x1"}
TIMEOUT_SECONDS = 1
FINISH_WITHIN_SECONDS = 240


def _vintage_table() -> pd.DataFrame:
    rng = np.random.default_rng(11)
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
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)


def _body(workflow_config: dict, **vintage_cv) -> dict:
    return {
        "data_file_id": FILE_ID,
        "workflow_config": workflow_config,
        "vintage_cv": {**VINTAGE_CV, **vintage_cv},
        "name": "outlives its request",
    }


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """The real app and backtest routes, reading and writing under a temporary folder."""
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


def _short_timeout_app(routes, timeout: float = TIMEOUT_SECONDS) -> FastAPI:
    """The real backtest router behind the real TimeoutMiddleware, with a short limit."""
    from config import settings
    from main import TimeoutMiddleware

    app = FastAPI()
    app.add_middleware(TimeoutMiddleware, timeout=timeout)
    app.include_router(routes.router, prefix=f"{settings.API_PREFIX}/backtest")
    return app


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


class _ServerSidePost:
    """One POST made to the app over ASGI, as a server makes it.

    ``answered`` is set, and the time noted, when the last byte of the response
    has been sent. ``call`` is the app call itself, which goes on until the
    app has nothing left to do for this request.
    """

    def __init__(self, app, path: str, body: dict):
        self._payload = json.dumps(body).encode()
        self._scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [
                (b"host", b"test"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(self._payload)).encode()),
            ],
            "server": ("test", 80),
            "client": ("127.0.0.1", 50000),
        }
        self._request_sent = False
        self._chunks: list = []
        self.status_code = None
        self.answered = asyncio.Event()
        self.started_at = time.monotonic()
        self.answered_at = None
        self.call = asyncio.create_task(app(self._scope, self._receive, self._send))

    async def _receive(self) -> dict:
        if not self._request_sent:
            self._request_sent = True
            return {"type": "http.request", "body": self._payload, "more_body": False}
        await asyncio.Event().wait()  # the connection stays open; nothing more arrives

    async def _send(self, message: dict) -> None:
        if message["type"] == "http.response.start":
            self.status_code = message["status"]
        elif message["type"] == "http.response.body":
            self._chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                self.answered_at = time.monotonic()
                self.answered.set()

    async def response(self) -> dict:
        await asyncio.wait_for(self.answered.wait(), timeout=60)
        return json.loads(b"".join(self._chunks))

    @property
    def waited(self) -> float:
        return self.answered_at - self.started_at


async def _running_id(client, run_task) -> str:
    """The id of the backtest the pending run request has started."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert not run_task.done(), f"the run ended before it was seen running: {run_task}"
        running = [
            row
            for row in (await client.get("/api/backtest/list")).json()
            if row["status"] == "running"
        ]
        if running:
            assert len(running) == 1
            return running[0]["backtest_id"]
        await asyncio.sleep(0.01)
    raise AssertionError("no running backtest was listed")


async def _wait_until_finished(client, backtest_id: str) -> dict:
    deadline = time.monotonic() + FINISH_WITHIN_SECONDS
    while time.monotonic() < deadline:
        response = await client.get(f"/api/backtest/status/{backtest_id}")
        assert response.status_code == 200, response.text
        if response.json()["status"] != "running":
            return response.json()
        await asyncio.sleep(0.1)
    raise AssertionError(f"backtest {backtest_id} was still running after the wait")


# ---------------------------------------------------------------------------
# Delete while running
# ---------------------------------------------------------------------------


def test_deleting_a_running_backtest_is_a_409_and_the_run_still_completes(backend):
    app, routes, backtest_dir = backend

    async def scenario():
        async with _client(app) as client:
            run_task = asyncio.create_task(
                client.post("/api/backtest/run", json=_body(SLOW_FOREST))
            )
            backtest_id = await _running_id(client, run_task)

            status_during = await client.get(f"/api/backtest/status/{backtest_id}")
            refused = await client.delete(f"/api/backtest/delete/{backtest_id}")
            results_during = await client.get(f"/api/backtest/results/{backtest_id}")
            still_running = not run_task.done()

            run = await run_task
            results_after = await client.get(f"/api/backtest/results/{backtest_id}")
            status_after = await client.get(f"/api/backtest/status/{backtest_id}")
            files_after_run = sorted(p.name for p in backtest_dir.iterdir())
            deleted = await client.delete(f"/api/backtest/delete/{backtest_id}")
            status_gone = await client.get(f"/api/backtest/status/{backtest_id}")
        return locals()

    seen = asyncio.run(scenario())
    backtest_id = seen["backtest_id"]

    # The delete arrived while the folds were fitting, and was refused.
    assert seen["still_running"] is True, "the run finished before the delete; make it slower"
    assert seen["status_during"].json()["status"] == "running"
    assert seen["refused"].status_code == 409, seen["refused"].text
    detail = seen["refused"].json()["detail"]
    assert backtest_id in detail
    assert "still running" in detail
    assert f"/api/backtest/status/{backtest_id}" in detail
    assert seen["results_during"].status_code == 400
    assert seen["results_during"].json()["detail"] == "Backtest is still running"

    # The run was not disturbed: it completed with real fold metrics.
    assert seen["run"].status_code == 200, seen["run"].text
    run = seen["run"].json()
    assert run["backtest_id"] == backtest_id
    assert run["status"] == "completed", run
    assert run["n_folds"] >= 2
    metrics = seen["results_after"].json()
    assert seen["results_after"].status_code == 200, seen["results_after"].text
    assert len(metrics["fold_metrics"]) == run["n_folds"]
    assert all(np.isfinite(fold["rmse"]) for fold in metrics["fold_metrics"])
    assert seen["status_after"].json()["status"] == "completed"
    assert seen["status_after"].json()["completed_at"] == run["completed_at"]
    assert seen["files_after_run"] == [
        f"{backtest_id}_meta.json",
        f"{backtest_id}_results.pkl",
        f"{backtest_id}_vintage_data.parquet",
    ]

    # Once finished it can be deleted, and it is gone from memory and disk.
    assert seen["deleted"].status_code == 200, seen["deleted"].text
    assert seen["status_gone"].status_code == 404
    assert routes._backtests == {}
    assert list(backtest_dir.iterdir()) == []


def test_readers_never_see_a_half_written_backtest_while_it_finishes(backend):
    """Status, results and drift are read non-stop across the moment a run completes."""
    app, routes, _ = backend

    async def scenario():
        answers = []
        async with _client(app) as client:
            run_task = asyncio.create_task(
                client.post("/api/backtest/run", json=_body(SLOW_FOREST))
            )
            backtest_id = await _running_id(client, run_task)
            deadline = time.monotonic() + FINISH_WITHIN_SECONDS
            # Keep reading until the run has answered, and three times more after it.
            reads_after_done = 0
            while reads_after_done < 3:
                assert time.monotonic() < deadline
                status = await client.get(f"/api/backtest/status/{backtest_id}")
                results = await client.get(f"/api/backtest/results/{backtest_id}")
                drift = await client.get(f"/api/backtest/drift-analysis/{backtest_id}")
                answers.append((status, results, drift))
                if run_task.done():
                    reads_after_done += 1
            run = await run_task
        return run, answers

    run, answers = asyncio.run(scenario())

    assert run.status_code == 200 and run.json()["status"] == "completed", run.text
    n_folds = run.json()["n_folds"]
    assert n_folds >= 2
    states = [status.json()["status"] for status, _, _ in answers]
    assert states[0] == "running" and states[-1] == "completed"
    assert states == sorted(states, key=["running", "completed"].index)
    for status, results, drift in answers:
        assert status.status_code == 200, status.text
        if status.json()["status"] == "completed":
            # Completed means the results are there, for every reader.
            assert results.status_code == 200, results.text
            assert len(results.json()["fold_metrics"]) == n_folds
            assert drift.status_code == 200, drift.text
        # Read a moment after the status: still running (400) or done (200), never a 500.
        assert results.status_code in (200, 400), results.text
        assert drift.status_code in (200, 400), drift.text


# ---------------------------------------------------------------------------
# The 504 path
# ---------------------------------------------------------------------------


def test_a_run_past_the_request_timeout_is_named_in_the_504_and_can_be_polled(backend):
    _, routes, backtest_dir = backend
    app = _short_timeout_app(routes)

    async def scenario():
        async with _client(app) as client:
            post = _ServerSidePost(app, "/api/backtest/run", _body(SLOW_FOREST))
            body = await post.response()
            working_after_the_504 = not post.call.done()
            status_then = await client.get(body["status_url"])
            results_then = await client.get(f"/api/backtest/results/{body['backtest_id']}")
            delete_then = await client.delete(f"/api/backtest/delete/{body['backtest_id']}")
            finished = await _wait_until_finished(client, body["backtest_id"])
            results = await client.get(f"/api/backtest/results/{body['backtest_id']}")
            listing = await client.get("/api/backtest/list")
            await asyncio.wait_for(post.call, timeout=60)
        return locals()

    seen = asyncio.run(scenario())
    post, body = seen["post"], seen["body"]
    backtest_id = body["backtest_id"]

    # The request gave up at the limit and said what it left running.
    assert post.status_code == 504
    assert TIMEOUT_SECONDS <= post.waited < TIMEOUT_SECONDS + 1.5, post.waited
    assert seen["working_after_the_504"] is True
    assert body["status"] == "running"
    assert body["status_url"] == f"/api/backtest/status/{backtest_id}"
    assert body["detail"].startswith(f"Request timed out after {TIMEOUT_SECONDS} seconds. ")
    assert "carries on in the background" in body["detail"]
    assert body["status_url"] in body["detail"]

    # Right after the 504 the backtest is recorded as running, and is left alone.
    assert seen["status_then"].status_code == 200, seen["status_then"].text
    assert seen["status_then"].json()["status"] == "running"
    assert seen["status_then"].json()["backtest_id"] == backtest_id
    assert seen["status_then"].json()["name"] == "outlives its request"
    assert seen["results_then"].status_code == 400
    assert seen["results_then"].json()["detail"] == "Backtest is still running"
    assert seen["delete_then"].status_code == 409, seen["delete_then"].text

    # It finishes in the background and its results are served by id.
    finished = seen["finished"]
    assert finished["status"] == "completed", finished
    assert finished["n_folds"] >= 2
    assert finished["completed_at"] is not None and finished["error"] is None
    assert seen["results"].status_code == 200, seen["results"].text
    fold_metrics = seen["results"].json()["fold_metrics"]
    assert len(fold_metrics) == finished["n_folds"]
    assert all(np.isfinite(fold["rmse"]) and fold["rmse"] > 0 for fold in fold_metrics)
    assert [(row["backtest_id"], row["status"]) for row in seen["listing"].json()] == [
        (backtest_id, "completed")
    ]
    meta = json.loads((backtest_dir / f"{backtest_id}_meta.json").read_text())
    assert meta["status"] == "completed"
    assert (backtest_dir / f"{backtest_id}_results.pkl").is_file()
    assert not list(backtest_dir.glob("*.tmp"))


def test_a_run_that_fails_after_the_timeout_reports_failed_with_its_error(backend):
    """Strict future predictors leave the forest nothing to predict from: every fold fails."""
    _, routes, _ = backend
    app = _short_timeout_app(routes)

    async def scenario():
        async with _client(app) as client:
            post = _ServerSidePost(
                app, "/api/backtest/run", _body(SLOW_FOREST, future_predictors="unavailable")
            )
            body = await post.response()
            status_then = await client.get(body["status_url"])
            finished = await _wait_until_finished(client, body["backtest_id"])
            results = await client.get(f"/api/backtest/results/{body['backtest_id']}")
            deleted = await client.delete(f"/api/backtest/delete/{body['backtest_id']}")
            await asyncio.wait_for(post.call, timeout=60)
        return locals()

    seen = asyncio.run(scenario())

    assert seen["post"].status_code == 504
    assert seen["body"]["status"] == "running"
    assert seen["status_then"].json()["status"] == "running"
    finished = seen["finished"]
    assert finished["status"] == "failed", finished
    assert "Every backtest fold failed" in finished["error"]
    assert "left blank (strict)" in finished["error"]
    assert finished["completed_at"] is not None
    assert seen["results"].status_code == 400
    assert finished["error"] in seen["results"].json()["detail"]
    # A failed backtest is finished, so it can be deleted.
    assert seen["deleted"].status_code == 200, seen["deleted"].text
    assert routes._backtests == {}


def test_a_refusal_that_lands_after_the_504_is_reported_as_failed(backend):
    """The file takes longer to read than the request waits, and is then refused.

    ``y ~ x1 + missing`` is refused once the columns are known, which is after
    the file has been read: 19,200 rows of 204 columns against a 0.05 s limit.
    """
    from config import settings

    _, routes, _ = backend
    app = _short_timeout_app(routes, timeout=0.05)
    table = pd.concat([_vintage_table()] * 200, ignore_index=True)
    extra = pd.DataFrame(
        np.random.default_rng(3).normal(size=(len(table), 200)),
        columns=[f"extra_{i}" for i in range(200)],
    )
    pd.concat([table, extra], axis=1).to_csv(settings.UPLOAD_DIR / f"{FILE_ID}.csv", index=False)

    async def scenario():
        async with _client(app) as client:
            post = _ServerSidePost(
                app, "/api/backtest/run", _body({**LINEAR, "formula": "y ~ x1 + missing"})
            )
            body = await post.response()
            finished = await _wait_until_finished(client, body["backtest_id"])
            await asyncio.wait_for(post.call, timeout=120)
        return locals()

    seen = asyncio.run(scenario())

    assert seen["post"].status_code == 504, seen["body"]
    assert seen["body"]["status"] == "running"
    finished = seen["finished"]
    assert finished["status"] == "failed", finished
    assert "Invalid formula" in finished["error"]
    assert "missing" in finished["error"]
    assert finished["completed_at"] is not None


def test_a_request_answered_in_time_is_unchanged_and_a_refusal_leaves_no_backtest(backend):
    _, routes, backtest_dir = backend
    app = _short_timeout_app(routes, timeout=60)

    async def scenario():
        async with _client(app) as client:
            done = await client.post("/api/backtest/run", json=_body(LINEAR))
            status = await client.get(f"/api/backtest/status/{done.json()['backtest_id']}")
            refused = await client.post(
                "/api/backtest/run", json=_body({**LINEAR, "formula": "y ~ x1 + I(x1**2)"})
            )
            listing = await client.get("/api/backtest/list")
            unknown = await client.get("/api/backtest/status/5b7d9f10-0000-4a6b-8d0f-1e3a5c7b9d99")
            unsafe = await client.get("/api/backtest/status/bad id!")
        return locals()

    seen = asyncio.run(scenario())
    done = seen["done"].json()

    assert seen["done"].status_code == 200, seen["done"].text
    assert done["status"] == "completed" and done["n_folds"] >= 2
    assert "status_url" not in done
    assert seen["status"].json() == done

    # A refusal the caller received directly is not kept as a failed backtest.
    assert seen["refused"].status_code == 400
    assert "Invalid formula" in seen["refused"].json()["detail"]
    assert [row["backtest_id"] for row in seen["listing"].json()] == [done["backtest_id"]]
    assert set(routes._backtests) == {done["backtest_id"]}

    assert seen["unknown"].status_code == 404
    assert seen["unsafe"].status_code == 400


# ---------------------------------------------------------------------------
# A refusal and a request that stops waiting, in either order
# ---------------------------------------------------------------------------


def _registered(routes, backtest_id: str):
    entry = {
        "backtest_id": backtest_id,
        "type": "backtest_run",
        "status": "running",
        "created_at": "2026-12-03T00:00:00",
        "completed_at": None,
        "results": None,
    }
    routes._backtests[backtest_id] = entry
    return routes._RunCall(backtest_id), entry


def test_a_refusal_after_the_request_gave_up_is_kept_as_failed_with_the_reason(backend):
    _, routes, _ = backend
    call, entry = _registered(routes, "5b7d9f10-0000-4a6b-8d0f-1e3a5c7b9d01")

    assert routes._abandon(call, entry) == "running"
    routes._record_refusal(call, "Invalid formula: I() is not allowed")

    status = routes._get_backtest_status_blocking(call.backtest_id)
    assert status.status == "failed"
    assert status.error == "Invalid formula: I() is not allowed"
    assert status.completed_at is not None


def test_a_refusal_in_the_instant_before_the_request_gave_up_is_kept_too(backend):
    _, routes, _ = backend
    call, entry = _registered(routes, "5b7d9f10-0000-4a6b-8d0f-1e3a5c7b9d02")

    routes._record_refusal(call, "Data file not found")
    assert call.backtest_id not in routes._backtests
    assert routes._abandon(call, entry) == "failed"

    status = routes._get_backtest_status_blocking(call.backtest_id)
    assert status.status == "failed"
    assert status.error == "Data file not found"


def test_giving_up_on_a_run_that_is_still_going_leaves_it_running(backend):
    _, routes, _ = backend
    call, entry = _registered(routes, "5b7d9f10-0000-4a6b-8d0f-1e3a5c7b9d03")

    assert routes._abandon(call, entry) == "running"

    status = routes._get_backtest_status_blocking(call.backtest_id)
    assert status.status == "running"
    assert status.error is None
