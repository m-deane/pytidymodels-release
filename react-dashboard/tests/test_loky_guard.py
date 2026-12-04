"""Loky pools from several server threads, and forecast routes off the event loop.

Full Playwright run (2026-12-04): two Signals as-of jobs ran at once in
``asyncio.to_thread`` workers, each in ``parallel_map`` (loky) with its own
``n_jobs``. joblib's shared executor deadlocked (one thread shutting it down
under loky's lock, the manager thread waiting for that lock to dispatch the
other call's batch). The next ``POST /api/forecast/generate`` reached MAPIE's
loky ``Parallel`` and blocked on the same lock, on the event loop, so the
server stopped answering every request, ``/health`` included.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from services.loky_guard import LOKY_SLOT, SerialLokyBackend, install_loky_guard  # noqa: E402

_THREADED_LOKY = textwrap.dedent(
    """
    import sys, threading, time
    sys.path.insert(0, sys.argv[1])
    from services.loky_guard import install_loky_guard
    install_loky_guard()
    from joblib import Parallel, delayed

    def work(x):
        time.sleep(0.01)
        return x

    def loop(n_jobs, out):
        for _ in range(15):
            got = Parallel(n_jobs=n_jobs, backend="loky")(delayed(work)(i) for i in range(40))
            assert got == list(range(40))
        out.append(n_jobs)

    if __name__ == "__main__":
        out = []
        threads = [threading.Thread(target=loop, args=(n, out), daemon=True) for n in (2, 3, 4)]
        for t in threads:
            t.start()
        deadline = time.time() + 90
        for t in threads:
            t.join(timeout=max(0.1, deadline - time.time()))
        print("finished", sorted(out))
        sys.exit(0 if sorted(out) == [2, 3, 4] else 3)
    """
)


def test_threads_with_different_n_jobs_finish(tmp_path):
    """Unguarded, joblib 1.6.0 deadlocks this within a minute (verified by hand)."""
    script = tmp_path / "threaded_loky.py"
    script.write_text(_THREADED_LOKY, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output=True,
        text=True,
        timeout=150,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "finished [2, 3, 4]" in done.stdout


def test_server_installs_the_guard():
    import main  # noqa: F401

    assert joblib.parallel.BACKENDS["loky"] is SerialLokyBackend
    assert type(joblib.Parallel(n_jobs=2)._backend) is SerialLokyBackend


def _holding_the_pool_elsewhere():
    """Take LOKY_SLOT from a separate thread, as a long workflow run would."""
    taken, done = threading.Event(), threading.Event()

    def hold():
        assert LOKY_SLOT.try_acquire()
        taken.set()
        done.wait(timeout=300)
        LOKY_SLOT.release()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert taken.wait(timeout=10)
    return holder, done


def test_a_call_while_another_thread_holds_the_pool_runs_in_its_own_thread():
    install_loky_guard()
    holder, done = _holding_the_pool_elsewhere()
    try:
        started = time.time()
        got = joblib.Parallel(n_jobs=2)(joblib.delayed(abs)(-i) for i in range(5))
        assert got == [0, 1, 2, 3, 4]
        assert time.time() - started < 10
        assert LOKY_SLOT.held
    finally:
        done.set()
        holder.join(timeout=10)
    assert not LOKY_SLOT.held


def _fitted_run(results_dir: Path) -> None:
    from py_parsnip.models.linear_reg import linear_reg
    from py_workflows import workflow

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24, freq="D"),
            "x": [float(i) for i in range(24)],
            "y": [0.5 * i + (i % 3) for i in range(24)],
        }
    )
    fitted = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(frame)
    joblib.dump(fitted, results_dir / "jobfit_fitted.pkl")
    (results_dir / "jobfit.json").write_text('{"outputs": []}', encoding="utf-8")


_FORECAST_BODY = {
    "workflow_id": "jobfit",
    "h": 3,
    "frequency": "D",
    "conf_interval": 0.9,
    "new_data": [
        {"date": "2020-01-25", "x": 24.0},
        {"date": "2020-01-26", "x": 25.0},
        {"date": "2020-01-27", "x": 26.0},
    ],
}


def _forecast_app(tmp_path, monkeypatch):
    from api.routes import forecast as forecast_route

    monkeypatch.setattr(forecast_route.settings, "RESULTS_DIR", tmp_path)
    _fitted_run(tmp_path)
    app = FastAPI()
    app.include_router(forecast_route.router, prefix="/api/forecast")

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    return app, forecast_route


def test_forecast_interval_does_not_queue_behind_a_held_pool(tmp_path, monkeypatch):
    """The conformal interval (MAPIE, n_jobs=-1) runs while a long job holds the pool."""
    install_loky_guard()
    app, _ = _forecast_app(tmp_path, monkeypatch)
    holder, done = _holding_the_pool_elsewhere()
    try:
        with TestClient(app) as client:
            started = time.time()
            response = client.post("/api/forecast/generate", json=_FORECAST_BODY)
            elapsed = time.time() - started
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["coverage"] == 0.9
        assert len(body["lower"]) == 3 and len(body["upper"]) == 3
        assert elapsed < 60
        assert LOKY_SLOT.held
    finally:
        done.set()
        holder.join(timeout=10)


def test_a_slow_forecast_leaves_the_server_answering(tmp_path, monkeypatch):
    """generate_forecast runs in the thread pool, so a blocked forecast keeps the event loop free."""
    app, forecast_route = _forecast_app(tmp_path, monkeypatch)
    real = forecast_route._try_forecast_from_pkl
    entered, go_on = threading.Event(), threading.Event()

    def slow(**kwargs):
        entered.set()
        go_on.wait(timeout=120)
        return real(**kwargs)

    monkeypatch.setattr(forecast_route, "_try_forecast_from_pkl", slow)
    with TestClient(app) as client:
        forecast = {}
        worker = threading.Thread(
            target=lambda: forecast.update(response=client.post("/api/forecast/generate", json=_FORECAST_BODY)),
            daemon=True,
        )
        worker.start()
        try:
            assert entered.wait(timeout=30)
            pinged = {}
            pinger = threading.Thread(target=lambda: pinged.update(response=client.get("/ping")), daemon=True)
            pinger.start()
            pinger.join(timeout=10)
            assert pinged.get("response") is not None, "the server stopped answering"
            assert pinged["response"].status_code == 200
            assert "response" not in forecast
        finally:
            go_on.set()
        worker.join(timeout=120)
    assert forecast["response"].status_code == 200, forecast["response"].text
