"""Progress of a Feature Selection run in flight (GET /run/{run_id}/status).

Real child processes and real py_recipes steps, no mocks. The blocking method
is ``step_select_stability`` with ten million bootstrap rounds; every test that
starts it cancels it.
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

FILE_ID = "fs_status_fixture"
OUTCOME = "y"
GROUP = "region"
FAST = {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}
GROUPED = {"step": "step_select_grouped", "params": {}}
BLOCKING = {"step": "step_select_stability", "params": {"n_bootstrap": 10_000_000}}
#: Seconds allowed for child start-up (importing py_recipes) on a loaded machine.
STARTUP_SECONDS = 600.0
CANCEL_SECONDS = 8.0
TEARDOWN_SECONDS = 60.0
_THREADS: list = []


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261203)
    parts = []
    for label in ("A", "B"):
        n = 80
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        y = 2.0 * x1 - x2 + rng.normal(0.0, 0.5, size=n)
        parts.append(pd.DataFrame({GROUP: label, "x1": x1, "x2": x2, OUTCOME: y}))
    return pd.concat(parts, ignore_index=True)


def _method_children() -> list:
    found = []
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() != psutil.STATUS_ZOMBIE and "spawn_main" in " ".join(child.cmdline()):
                found.append(child)
        except psutil.NoSuchProcess:
            continue
    return found


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    _THREADS.clear()
    try:
        yield TestClient(app)
    finally:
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
            if not any(thread.is_alive() for thread in _THREADS):
                break
            time.sleep(0.05)
        _THREADS.clear()
        with svc._LIVE_RUNS_LOCK:
            svc._LIVE_RUNS.clear()
            svc._RUN_PROGRESS.clear()
        data_routes._data_cache.pop(FILE_ID, None)


def _wait_for(condition, what: str):
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out waiting for " + what)


def _start(client, methods, run_id, **extra):
    holder = {}

    def _post():
        holder["response"] = client.post(
            "/api/feature-selection/run",
            json={
                "file_id": FILE_ID,
                "outcome": OUTCOME,
                "methods": methods,
                "n_jobs": 2,
                "run_id": run_id,
                **extra,
            },
        )

    thread = threading.Thread(target=_post, daemon=True)
    _THREADS.append(thread)
    thread.start()
    return thread, holder


def _status(client, run_id):
    return client.get("/api/feature-selection/run/{0}/status".format(run_id))


# --- The progress record itself -------------------------------------------------


def test_a_method_moves_from_pending_to_running_to_its_result():
    progress = svc.RunProgress()
    progress.declare(0, "step_a", 3)  # full-data run plus two folds
    progress.declare(1, "step_b", 0, skipped=True)
    snap = progress.snapshot()
    assert [m["status"] for m in snap["methods"]] == ["pending", "skipped"]
    assert snap["tasks_total"] == 3 and snap["tasks_done"] == 0 and snap["tasks_running"] == 0
    assert snap["methods"][0]["seconds"] is None

    progress.task_started(0)
    progress.task_started(0)
    snap = progress.snapshot()
    assert snap["methods"][0]["status"] == "running" and snap["tasks_running"] == 2
    assert snap["methods"][0]["seconds"] is not None

    progress.task_finished(0, 0, "error")  # a fold failed: the method is still running
    snap = progress.snapshot()
    assert snap["methods"][0]["status"] == "running"
    assert snap["methods"][0]["tasks_done"] == 1 and snap["tasks_running"] == 1

    progress.task_finished(0, None, "ok")  # the full-data run
    progress.task_started(0)
    progress.task_finished(0, 1, "ok")
    snap = progress.snapshot()
    # Done: the method's state is its full-data run's, not the failed fold's.
    assert snap["methods"][0]["status"] == "ok"
    assert snap["tasks_done"] == 3 and snap["tasks_running"] == 0
    first = snap["methods"][0]["seconds"]
    time.sleep(0.05)
    assert progress.snapshot()["methods"][0]["seconds"] == first  # the clock stops at the end


def test_a_task_cancelled_before_it_started_does_not_touch_the_running_count():
    progress = svc.RunProgress()
    progress.declare(0, "step_a", 2)
    progress.task_started(0)
    progress.task_finished(0, 1, "cancelled", started=False)
    snap = progress.snapshot()
    assert snap["tasks_running"] == 1 and snap["tasks_done"] == 1
    progress.task_finished(0, None, "cancelled")
    assert progress.snapshot()["methods"][0]["status"] == "cancelled"


def test_a_finished_service_run_reports_every_task_done_per_group(client):
    progress = svc.RunProgress()
    report = svc.run_feature_selection(
        file_id=FILE_ID,
        outcome=OUTCOME,
        methods=[FAST, GROUPED],
        group_column=GROUP,
        per_group=True,
        stability_folds=2,
        n_jobs=2,
        progress=progress,
    )
    assert report["groups_run"] == ["A", "B"]
    snap = progress.snapshot()
    assert [(m["group"], m["step"], m["status"]) for m in snap["methods"]] == [
        ("A", FAST["step"], "ok"),
        ("A", GROUPED["step"], "skipped"),
        ("B", FAST["step"], "ok"),
        ("B", GROUPED["step"], "skipped"),
    ]
    fast = [m for m in snap["methods"] if m["status"] == "ok"]
    # One full-data run and two folds for each group; a skipped method starts no task.
    assert all(m["tasks_total"] == 3 and m["tasks_done"] == 3 for m in fast)
    assert snap["tasks_total"] == 6 and snap["tasks_done"] == 6 and snap["tasks_running"] == 0


# --- The route ------------------------------------------------------------------


def test_status_fills_in_as_methods_finish_and_ends_with_the_run(client):
    run_id = "status-run-0001"
    thread, holder = _start(client, [FAST, BLOCKING, GROUPED], run_id)

    def _fast_done():
        response = _status(client, run_id)
        if response.status_code != 200:
            return None
        payload = response.json()
        by_step = {m["step"]: m for m in payload["methods"]}
        fast = by_step.get(FAST["step"])
        blocking = by_step.get(BLOCKING["step"])
        if fast and blocking and fast["status"] == "ok" and blocking["status"] == "running":
            return payload
        return None

    payload = _wait_for(_fast_done, "the fast method to finish while the slow one runs")
    assert payload["run_id"] == run_id
    assert payload["cancelling"] is False
    assert (
        payload["tasks_total"] == 2 and payload["tasks_done"] == 1 and payload["tasks_running"] == 1
    )
    by_step = {m["step"]: m for m in payload["methods"]}
    assert [m["step"] for m in payload["methods"]] == [
        FAST["step"],
        BLOCKING["step"],
        GROUPED["step"],
    ]
    assert by_step[FAST["step"]]["seconds"] is not None
    assert by_step[BLOCKING["step"]]["tasks_done"] == 0
    # No group column was sent, so the grouped step is skipped from the start.
    assert by_step[GROUPED["step"]]["status"] == "skipped"
    assert by_step[GROUPED["step"]]["group"] is None
    assert payload["elapsed_seconds"] > 0
    # Only names, counts and times: no selection leaves through this route.
    assert set(by_step[FAST["step"]]) == set(fs_route.MethodProgress.model_fields)

    assert client.post("/api/feature-selection/run/{0}/cancel".format(run_id)).status_code == 200
    thread.join(CANCEL_SECONDS)
    assert not thread.is_alive(), "the cancelled run did not return"
    results = {r["step"]: r["status"] for r in holder["response"].json()["results"]}
    assert results == {
        FAST["step"]: "ok",
        BLOCKING["step"]: "cancelled",
        GROUPED["step"]: "skipped",
    }
    # The run is over: its status is gone with it.
    assert _status(client, run_id).status_code == 404
    assert svc._RUN_PROGRESS == {} and svc._LIVE_RUNS == {}


def test_status_of_an_unknown_run_is_404_with_a_plain_message(client):
    response = _status(client, "no-such-run-0001")
    assert response.status_code == 404
    assert response.json() == {"detail": "No feature-selection run in progress with this id."}


def test_malformed_run_id_is_422(client):
    assert _status(client, "bad id!").status_code in (404, 422)
    assert _status(client, "short").status_code == 422
    assert _status(client, "x" * 65).status_code == 422


def test_a_run_without_a_run_id_has_no_status_and_still_runs(client):
    response = client.post(
        "/api/feature-selection/run",
        json={"file_id": FILE_ID, "outcome": OUTCOME, "methods": [FAST]},
    )
    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["status"] == "ok"
    assert svc._RUN_PROGRESS == {}
