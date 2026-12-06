"""How many processes one Feature Selection run can start.

A run starts one spawn process per method task, at most
``_worker_count(n_jobs, tasks)`` (n_jobs capped at the cores and the task
count) alive at once. A method process cannot start processes of its own: it
is started with ``daemon=True``, so joblib's loky backend runs any
``n_jobs=-1`` loop inside it with one worker ("Loky-backed parallel loops
cannot be called in a multiprocessing, setting n_jobs=1") and the standard
library refuses to start a child of a daemonic process. Without that, a step
such as ``step_select_permutation`` (``n_jobs`` published with a default of -1)
would open a pool of cpu_count workers inside every method process.

These tests start real runs through ``POST /api/feature-selection/run`` on the
bundled ``backend/sample_data/gdist_fvm.csv`` with ``step_select_permutation``
at ``n_jobs=-1`` and the run itself at ``n_jobs=-1``, sample every descendant
process of the test process while the run is in flight, and check that

* no more than the run's method-process count is ever alive (pooled with
  stability folds, and per group with stability folds);
* every process seen during the run has exited once the request returns,
  whether the run completed or was cancelled.

No mocks: real py_recipes steps in real child processes.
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
FILE_ID = "fs_process_limit_fixture"
OUTCOME = "target_gasoil_spread_m2m3"
GROUP = "group"
PREDICTORS = ["brent", "wti", "dubai", "temperature", "demand_index"]
#: Seconds allowed for a run (child interpreters import py_recipes first).
RUN_SECONDS = 600.0
#: Seconds a cancelled run may take to return.
RETURN_SECONDS = 60.0


def _permutation(n_repeats: int) -> dict:
    # n_jobs=-1 asks permutation_importance for one worker per core.
    return {
        "step": "step_select_permutation",
        "params": {"n_jobs": -1, "n_repeats": n_repeats, "top_n": 2},
    }


def _is_resource_tracker(proc: psutil.Process) -> bool:
    return "resource_tracker" in " ".join(proc.cmdline())


def _live_descendants() -> dict:
    """pid -> command line of every live descendant except the resource tracker."""
    found = {}
    for child in psutil.Process().children(recursive=True):
        try:
            if child.status() == psutil.STATUS_ZOMBIE or _is_resource_tracker(child):
                continue
            found[child.pid] = " ".join(child.cmdline())
        except psutil.NoSuchProcess:
            continue
    return found


def _still_alive(pids) -> list:
    alive = []
    for pid in pids:
        try:
            proc = psutil.Process(pid)
            if proc.status() != psutil.STATUS_ZOMBIE:
                alive.append(pid)
        except psutil.NoSuchProcess:
            continue
    return alive


def _kill(pids) -> None:
    for pid in pids:
        try:
            psutil.Process(pid).kill()
        except psutil.NoSuchProcess:
            pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    frame = pd.read_csv(SAMPLE_CSV)
    data_routes._data_cache[FILE_ID] = frame[PREDICTORS + [GROUP, OUTCOME]]
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        with svc._LIVE_RUNS_LOCK:
            live = list(svc._LIVE_RUNS.values())
        for cancel in live:
            cancel.set()
        data_routes._data_cache.pop(FILE_ID, None)


class _SampledRun:
    """POST /run on a thread while the main thread samples the process tree."""

    def __init__(self, client, body):
        self.response = None
        self.peak = 0
        self.peak_snapshot: dict = {}
        self.seen: dict = {}
        self._thread = threading.Thread(target=self._post, args=(client, body), daemon=True)

    def _post(self, client, body):
        self.response = client.post("/api/feature-selection/run", json=body)

    def start(self):
        self._thread.start()
        return self

    def sample_until(self, stop, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while self._thread.is_alive() and time.monotonic() < deadline:
            live = _live_descendants()
            self.seen.update(live)
            if len(live) > self.peak:
                self.peak = len(live)
                self.peak_snapshot = live
            if stop():
                return
            time.sleep(0.05)

    def join(self, timeout: float):
        self._thread.join(timeout)
        if self._thread.is_alive():
            _kill(self.seen)
            raise AssertionError("the run did not return")
        return self.response


def _body(methods, **extra):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": methods, "n_jobs": -1}
    body.update(extra)
    return body


def _assert_all_exited(run: _SampledRun) -> None:
    # Give the kernel a moment to reap; any process still alive outlived its run.
    deadline = time.monotonic() + 10.0
    alive = _still_alive(run.seen)
    while alive and time.monotonic() < deadline:
        time.sleep(0.1)
        alive = _still_alive(run.seen)
    if alive:
        leftovers = {pid: run.seen[pid] for pid in alive}
        _kill(alive)
        raise AssertionError("processes outlived the run: {0}".format(leftovers))


def test_pooled_run_with_folds_never_exceeds_its_method_processes(client):
    folds = 3
    n_tasks = 1 + folds
    method_processes = svc._worker_count(-1, n_tasks)
    run = _SampledRun(client, _body([_permutation(200)], stability_folds=folds)).start()
    run.sample_until(lambda: False, RUN_SECONDS)
    response = run.join(RETURN_SECONDS)

    assert response.status_code == 200, response.text
    result = response.json()["results"][0]
    assert result["status"] == "ok", result
    assert "n_jobs=-1" in result["code"]
    assert run.peak >= 1, "no method process was seen; the sampling is broken"
    assert run.peak <= method_processes, (
        "one run had {0} processes alive at once, more than its {1} method processes: "
        "{2}".format(run.peak, method_processes, run.peak_snapshot)
    )
    _assert_all_exited(run)


def test_cancelled_per_group_run_leaves_no_process_behind(client):
    folds = 2
    groups = sorted(data_routes._data_cache[FILE_ID][GROUP].astype(str).unique())
    n_tasks = len(groups) * (1 + folds)
    method_processes = svc._worker_count(-1, n_tasks)
    run_id = "process-limit-per-group-0001"
    run = _SampledRun(
        client,
        _body(
            # Enough repeats that the run is still inside permutation_importance
            # when it is cancelled.
            [_permutation(100_000)],
            run_id=run_id,
            per_group=True,
            group_column=GROUP,
            stability_folds=folds,
        ),
    ).start()

    started_at = []

    def _all_started() -> bool:
        if run.peak >= method_processes and not started_at:
            started_at.append(time.monotonic())
        # Keep sampling for a while once every method process is up, so a
        # pool opened by permutation_importance would be seen.
        return bool(started_at) and time.monotonic() - started_at[0] > 20.0

    run.sample_until(_all_started, RUN_SECONDS)
    assert started_at, "the method processes did not all start"
    cancel = client.post("/api/feature-selection/run/{0}/cancel".format(run_id))
    assert cancel.status_code == 200, cancel.text
    response = run.join(RETURN_SECONDS)

    assert response.status_code == 200, response.text
    assert response.json()["cancelled"] is True
    assert run.peak <= method_processes, (
        "one run had {0} processes alive at once, more than its {1} method processes: "
        "{2}".format(run.peak, method_processes, run.peak_snapshot)
    )
    _assert_all_exited(run)
