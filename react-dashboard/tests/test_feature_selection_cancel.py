"""Cancelling a Feature Selection run.

Real child processes and real py_recipes steps, no mocks. The blocking method
is ``step_select_stability`` with ten million bootstrap rounds, which would run
for hours if it were not cancelled.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from services import feature_selection_service as svc  # noqa: E402

FILE_ID = "fs_cancel_fixture"
OUTCOME = "y"
FAST = {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}
BLOCKING = {
    "step": "step_select_stability",
    "params": {"n_bootstrap": 10_000_000},
}
#: Seconds allowed for child start-up (importing py_recipes) before a test gives up.
#: Generous on purpose: on a loaded machine two spawned interpreters can take
#: minutes to appear, and a short bound fails the test for a slow start alone.
STARTUP_SECONDS = 600.0
#: Seconds the fixture finalizer waits for a still-running request to return.
TEARDOWN_SECONDS = 60.0
#: Request threads started by the current test; the fixture finalizer joins them.
_BACKGROUND_THREADS: list = []
#: Seconds a cancelled run may take to return once the cancel request is answered.
CANCEL_SECONDS = 8.0


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261115)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "noise": rng.normal(size=n),
            "near_const": 5.0 + rng.normal(0.0, 1e-4, size=n),
            OUTCOME: 2.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.5, size=n),
        }
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    _BACKGROUND_THREADS.clear()
    try:
        yield TestClient(app)
    finally:
        _stop_everything()
        data_routes._data_cache.pop(FILE_ID, None)


def _stop_everything() -> None:
    """Leave no run behind, whether or not the test passed.

    Every run still in flight is cancelled, its method processes are killed and
    its request thread is joined, so the run releases its slot and removes its
    own registry entry. Whatever is left in the registry is then dropped, so a
    failed test cannot fail the tests after it.
    """
    with svc._LIVE_RUNS_LOCK:
        live = list(svc._LIVE_RUNS.values())
    for cancel in live:
        cancel.set()
    deadline = time.monotonic() + TEARDOWN_SECONDS
    while time.monotonic() < deadline:
        for child in _method_children():
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        if not any(thread.is_alive() for thread in _BACKGROUND_THREADS):
            break
        time.sleep(0.05)
    for child in _method_children():
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    _BACKGROUND_THREADS.clear()
    with svc._LIVE_RUNS_LOCK:
        svc._LIVE_RUNS.clear()


def _method_children() -> list:
    """Live method processes of this test process (not the resource tracker)."""
    found = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() != psutil.STATUS_ZOMBIE and "spawn_main" in " ".join(child.cmdline()):
                found.append(child)
        except psutil.NoSuchProcess:
            continue
    return found


def _wait_for(condition, what: str) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError("timed out waiting for " + what)


class _BackgroundRun:
    """POST /run on a thread, so the test can cancel it while it is in flight."""

    def __init__(self, client, methods, run_id, n_jobs):
        self.response = None
        self.finished_at = None
        self._thread = threading.Thread(
            target=self._post, args=(client, methods, run_id, n_jobs), daemon=True
        )
        _BACKGROUND_THREADS.append(self._thread)
        self._thread.start()

    def _post(self, client, methods, run_id, n_jobs):
        self.response = client.post(
            "/api/feature-selection/run",
            json={
                "file_id": FILE_ID,
                "outcome": OUTCOME,
                "methods": methods,
                "n_jobs": n_jobs,
                "run_id": run_id,
            },
        )
        self.finished_at = time.monotonic()

    def join(self, timeout: float):
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "the cancelled run did not return"
        return self.response


def _cancel(client, run_id):
    return client.post("/api/feature-selection/run/{0}/cancel".format(run_id))


def _comparable(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != "elapsed_seconds"}


def test_cancel_kills_the_blocking_method_and_keeps_the_finished_one(client):
    run_id = "cancel-test-run-0001"
    run = _BackgroundRun(client, [FAST, BLOCKING], run_id, n_jobs=2)
    # Both methods start at once. When the fast one's process has gone, only
    # the blocking method is still running.
    _wait_for(lambda: len(_method_children()) == 2, "both method processes to start")
    _wait_for(lambda: len(_method_children()) == 1, "the fast method to finish")
    assert run.response is None

    cancelled_at = time.monotonic()
    response = _cancel(client, run_id)
    assert response.status_code == 200, response.text
    assert response.json() == {"run_id": run_id, "cancelling": True}

    run_response = run.join(CANCEL_SECONDS)
    assert run.finished_at - cancelled_at < CANCEL_SECONDS
    assert run_response.status_code == 200, run_response.text
    payload = run_response.json()
    assert payload["cancelled"] is True
    fast, blocking = payload["results"]
    assert fast["status"] == "ok"
    assert blocking["step"] == "step_select_stability"
    assert blocking["status"] == "cancelled"
    assert blocking["error"]
    assert blocking["kept"] == [] and blocking["dropped"] == [] and blocking["scores"] == {}
    # Consensus counts the finished method only.
    assert all(row["n_methods"] == 1 for row in payload["consensus"])

    # No method process survives, the registry is empty and both slots are free.
    assert _method_children() == []
    assert svc._LIVE_RUNS == {}
    held = [svc._RUN_SLOTS.acquire(blocking=False) for _ in range(2)]
    for ok in held:
        if ok:
            svc._RUN_SLOTS.release()
    assert held == [True, True]

    # A finished run cannot be cancelled.
    assert _cancel(client, run_id).status_code == 404

    # A new run is accepted, and the finished method's result in the cancelled
    # run equals its result in this uncancelled one.
    fresh = client.post(
        "/api/feature-selection/run",
        json={"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST], "run_id": run_id},
    )
    assert fresh.status_code == 200, fresh.text
    fresh_payload = fresh.json()
    assert fresh_payload["cancelled"] is False
    assert _comparable(fresh_payload["results"][0]) == _comparable(fast)
    assert svc._LIVE_RUNS == {}


def test_cancel_stops_methods_that_have_not_started(client):
    run_id = "cancel-test-run-0002"
    # One worker: the fast method waits behind the blocking one.
    run = _BackgroundRun(client, [BLOCKING, FAST], run_id, n_jobs=1)
    _wait_for(lambda: len(_method_children()) == 1, "the blocking method process to start")

    assert _cancel(client, run_id).status_code == 200
    run_response = run.join(CANCEL_SECONDS)
    assert run_response.status_code == 200, run_response.text
    payload = run_response.json()
    assert payload["cancelled"] is True
    assert [r["status"] for r in payload["results"]] == ["cancelled", "cancelled"]
    never_started = payload["results"][1]
    assert never_started["elapsed_seconds"] == 0.0
    assert never_started["kept"] == [] and never_started["code"] == ""
    assert all(row["n_methods"] == 0 for row in payload["consensus"])
    assert _method_children() == []
    assert svc._LIVE_RUNS == {}


def test_cancel_unknown_run_is_404(client):
    response = _cancel(client, "no-such-run-0000")
    assert response.status_code == 404, response.text


def test_malformed_run_id_is_422(client):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST], "run_id": "bad id!"}
    assert client.post("/api/feature-selection/run", json=body).status_code == 422
    assert _cancel(client, "short").status_code == 422
    assert svc._LIVE_RUNS == {}


def test_failed_run_leaves_no_registry_entry_and_frees_its_slot(client):
    body = {
        "file_id": "missing_file",
        "outcome": OUTCOME,
        "methods": [FAST],
        "run_id": "failed-run-0001",
    }
    assert client.post("/api/feature-selection/run", json=body).status_code == 404
    assert svc._LIVE_RUNS == {}
    assert svc._RUN_SLOTS.acquire(blocking=False)
    svc._RUN_SLOTS.release()


def test_duplicate_live_run_id_is_409_and_keeps_the_first_run(client):
    run_id = "duplicate-run-0001"
    cancel = svc.register_run(run_id)
    try:
        body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST], "run_id": run_id}
        response = client.post("/api/feature-selection/run", json=body)
        assert response.status_code == 409, response.text
        # The refused request neither removed the first run's entry nor kept a slot.
        assert svc._LIVE_RUNS == {run_id: cancel}
        assert svc._RUN_SLOTS.acquire(blocking=False)
        svc._RUN_SLOTS.release()
    finally:
        svc.unregister_run(run_id)


def test_without_a_limit_a_finished_run_is_not_timed_out(client):
    assert settings.FEATURE_SELECTION_MAX_RUN_SECONDS == 0
    response = client.post(
        "/api/feature-selection/run",
        json={"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["timed_out"] is False
    assert body["cancelled"] is False
    assert body["results"][0]["status"] == "ok"


def test_an_operator_limit_stops_a_run_that_reaches_it(client, monkeypatch):
    """FEATURE_SELECTION_MAX_RUN_SECONDS stops the blocking method; the fast one keeps its result."""
    limit = 90.0
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_RUN_SECONDS", limit)
    started = time.monotonic()
    response = client.post(
        "/api/feature-selection/run",
        json={"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST, BLOCKING], "n_jobs": 2},
    )
    elapsed = time.monotonic() - started
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["timed_out"] is True
    assert body["cancelled"] is True
    by_step = {r["step"]: r for r in body["results"]}
    assert by_step[FAST["step"]]["status"] == "ok"
    stopped = by_step[BLOCKING["step"]]
    assert stopped["status"] == "cancelled"
    assert "maximum run time of 90 seconds" in stopped["error"]
    assert any("maximum run time" in w for w in body["warnings"])
    assert limit <= elapsed < limit + 30
    _wait_for(lambda: not _method_children(), "the stopped method process to exit")
