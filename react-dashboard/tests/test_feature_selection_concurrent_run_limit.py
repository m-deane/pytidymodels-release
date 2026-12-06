"""The server-wide limit on Feature Selection runs in flight.

``POST /api/feature-selection/run`` takes one of two run slots
(``services.feature_selection_service._RUN_SLOTS``) before it builds a task or
starts a process, and gives the slot back when the run ends. These tests start
real runs on a bundled CSV (``backend/sample_data/gdist_fvm.csv``, two groups)
with real py_recipes steps in real child processes, no mocks, and check that:

* while two runs are in flight a third is refused with HTTP 429 in every path
  (pooled, per group, pooled with stability folds), before it registers a run
  or starts a process;
* a run gives its slot back when it completes, fails, is cancelled or reaches
  ``FEATURE_SELECTION_MAX_RUN_SECONDS``.

The blocking method is ``step_select_stability`` with ten million bootstrap
rounds, which would run for hours unless it is cancelled or timed out.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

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

SAMPLE_CSV = BACKEND / "sample_data" / "gdist_fvm.csv"
FILE_ID = "fs_concurrency_limit_fixture"
OUTCOME = "target_gasoil_spread_m2m3"
GROUP = "group"
FAST = {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}
BLOCKING = {"step": "step_select_stability", "params": {"n_bootstrap": 10_000_000}}
#: Seconds allowed for a child interpreter to start (importing py_recipes).
STARTUP_SECONDS = 600.0
#: Seconds a cancelled or timed-out run may take to return.
RETURN_SECONDS = 60.0
_BACKGROUND_THREADS: list = []


def _frame() -> pd.DataFrame:
    frame = pd.read_csv(SAMPLE_CSV)
    # Two groups of 1461 rows; a few predictors keep each method cheap.
    return frame[["brent", "wti", "dubai", "temperature", "demand_index", GROUP, OUTCOME]]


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


def _kill_children() -> None:
    for child in _method_children():
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass


def _stop_everything() -> None:
    """Cancel every run in flight and join its request thread, pass or fail."""
    with svc._LIVE_RUNS_LOCK:
        live = list(svc._LIVE_RUNS.values())
    for cancel in live:
        cancel.set()
    deadline = time.monotonic() + RETURN_SECONDS
    while time.monotonic() < deadline:
        _kill_children()
        if not any(thread.is_alive() for thread in _BACKGROUND_THREADS):
            break
        time.sleep(0.05)
    _kill_children()
    _BACKGROUND_THREADS.clear()
    with svc._LIVE_RUNS_LOCK:
        svc._LIVE_RUNS.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache[FILE_ID] = _frame()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    _BACKGROUND_THREADS.clear()
    assert _free_slots() == 2, "a run from an earlier test still holds a slot"
    try:
        yield TestClient(app)
    finally:
        _stop_everything()
        data_routes._data_cache.pop(FILE_ID, None)


def _free_slots() -> int:
    """How many run slots are free right now (each acquired slot is given back)."""
    held = []
    while svc._RUN_SLOTS.acquire(blocking=False):
        held.append(True)
    for _ in held:
        svc._RUN_SLOTS.release()
    return len(held)


def _body(methods, run_id=None, **extra):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": methods, "n_jobs": 1}
    if run_id is not None:
        body["run_id"] = run_id
    body.update(extra)
    return body


class _BackgroundRun:
    """POST /run on a thread, so the test can act while the run is in flight."""

    def __init__(self, client, body):
        self.response = None
        self._thread = threading.Thread(target=self._post, args=(client, body), daemon=True)
        _BACKGROUND_THREADS.append(self._thread)
        self._thread.start()

    def _post(self, client, body):
        self.response = client.post("/api/feature-selection/run", json=body)

    def join(self, timeout: float):
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "the run did not return"
        return self.response


def _wait_for(condition, what: str) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting for " + what)


def _cancel(client, run_id):
    return client.post("/api/feature-selection/run/{0}/cancel".format(run_id))


def test_third_run_is_refused_in_every_path_and_a_cancelled_run_frees_its_slot(client):
    pooled_id = "limit-pooled-folds-0001"
    grouped_id = "limit-per-group-0001"
    # Run 1: pooled with stability folds. Run 2: per group. One process each (n_jobs=1).
    pooled = _BackgroundRun(client, _body([BLOCKING], pooled_id, stability_folds=2))
    grouped = _BackgroundRun(
        client, _body([BLOCKING], grouped_id, per_group=True, group_column=GROUP)
    )
    _wait_for(lambda: len(_method_children()) == 2, "both runs' method processes to start")
    assert _free_slots() == 0
    with svc._LIVE_RUNS_LOCK:
        assert set(svc._LIVE_RUNS) == {pooled_id, grouped_id}

    refused_bodies = {
        "pooled": _body([FAST], "limit-refused-0001"),
        "per group": _body([FAST], "limit-refused-0002", per_group=True, group_column=GROUP),
        "stability folds": _body([FAST], "limit-refused-0003", stability_folds=3),
    }
    for path, body in refused_bodies.items():
        response = client.post("/api/feature-selection/run", json=body)
        assert response.status_code == 429, (path, response.text)
        detail = response.json()["detail"]
        assert "Two feature-selection runs are still in progress" in detail, detail
        assert "cancel" in detail.lower(), detail
        # Refused before it registered a run or started a process.
        with svc._LIVE_RUNS_LOCK:
            assert set(svc._LIVE_RUNS) == {pooled_id, grouped_id}, path
        assert len(_method_children()) == 2, path
        assert (
            client.get("/api/feature-selection/run/{0}/status".format(body["run_id"])).status_code
            == 404
        )

    # Cancelling one run gives its slot back; a new run is then accepted and completes.
    assert _cancel(client, pooled_id).status_code == 200
    pooled_response = pooled.join(RETURN_SECONDS)
    assert pooled_response.status_code == 200, pooled_response.text
    assert pooled_response.json()["cancelled"] is True
    assert _free_slots() == 1

    accepted = client.post("/api/feature-selection/run", json=_body([FAST]))
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["results"][0]["status"] == "ok"
    assert _free_slots() == 1

    assert _cancel(client, grouped_id).status_code == 200
    grouped_response = grouped.join(RETURN_SECONDS)
    assert grouped_response.status_code == 200, grouped_response.text
    payload = grouped_response.json()
    assert payload["per_group"] is True and payload["cancelled"] is True
    assert _free_slots() == 2
    assert _method_children() == []


def test_completed_runs_free_their_slots_in_every_path(client):
    bodies = [
        _body([FAST]),
        _body([FAST], stability_folds=2),
        _body([FAST], per_group=True, group_column=GROUP),
    ]
    # Three runs in a row: more than the two slots, so a slot leaked by an
    # earlier completion would turn a later run into a 429.
    for body in bodies + bodies:
        response = client.post("/api/feature-selection/run", json=body)
        assert response.status_code == 200, response.text
        assert _free_slots() == 2


def test_failed_runs_free_their_slots(client, monkeypatch):
    # A run refused inside the service after it took its slot: the per-group
    # task limit (2 groups x 1 method x (1 + 2 folds) = 6 processes > 1).
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_PER_GROUP_TASKS", 1)
    for _ in range(3):
        response = client.post(
            "/api/feature-selection/run",
            json=_body([FAST], per_group=True, group_column=GROUP, stability_folds=2),
        )
        assert response.status_code == 422, response.text
        assert _free_slots() == 2
    # An unknown outcome is refused inside the service too.
    for _ in range(3):
        response = client.post(
            "/api/feature-selection/run", json={**_body([FAST]), "outcome": "no_such_column"}
        )
        assert response.status_code in (400, 404, 422), response.text
        assert _free_slots() == 2
    assert _method_children() == []


def test_timed_out_runs_free_their_slots(client, monkeypatch):
    monkeypatch.setattr(settings, "FEATURE_SELECTION_MAX_RUN_SECONDS", 3)
    for body in (
        _body([BLOCKING], stability_folds=2),
        _body([BLOCKING], per_group=True, group_column=GROUP),
    ):
        response = client.post("/api/feature-selection/run", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["timed_out"] is True
        assert _free_slots() == 2
        _wait_for(lambda: _method_children() == [], "the timed-out run's processes to exit")
    # With both slots back, two blocking runs can be in flight again.
    first = _BackgroundRun(client, _body([BLOCKING]))
    second = _BackgroundRun(client, _body([BLOCKING]))
    first.join(STARTUP_SECONDS)
    second.join(STARTUP_SECONDS)
    assert first.response.status_code == 200 and second.response.status_code == 200
    assert first.response.json()["timed_out"] and second.response.json()["timed_out"]
    assert _free_slots() == 2
