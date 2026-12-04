"""Slow result, stacking, story and export routes run off the event loop.

FastAPI runs a plain ``def`` handler in its thread pool and an ``async def``
handler on the event loop. These routes never await anything, but they load
pickles, refit or blend models, build stories and render reports, so as
``async def`` handlers one slow request stopped the server answering every
other request (the same failure the forecast and conformal routes had, see
``test_loky_guard.py``).

Each test below holds one route inside its first blocking helper (the real
helper, wrapped so it waits on an event before running), then asks a fast
route for an answer. The fast answer must arrive while the slow request is
still waiting.
"""

from __future__ import annotations

import inspect
import sys
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import export as export_route  # noqa: E402
from api.routes import results as results_route  # noqa: E402
from api.routes import stacks as stacks_route  # noqa: E402
from api.routes import story as story_route  # noqa: E402

THREAD_POOL_ROUTES = [
    (results_route, "get_pdp_data"),
    (stacks_route, "create_stack"),
    (stacks_route, "fit_stack"),
    (stacks_route, "predict_stack"),
    (stacks_route, "get_stack_weights"),
    (stacks_route, "list_stacks"),
    (stacks_route, "delete_stack"),
    (story_route, "create_story"),
    (story_route, "create_story_from_job"),
    (story_route, "get_llm_status"),
    (export_route, "export_csv"),
    (export_route, "export_json"),
    (export_route, "export_parquet"),
    (export_route, "export_pdf"),
    (export_route, "export_pptx"),
    (export_route, "export_html"),
    (export_route, "export_dashboard_snapshot"),
    (export_route, "export_chart"),
    (export_route, "download_file"),
    (export_route, "export_sql"),
]


@pytest.mark.parametrize(
    "module,name", THREAD_POOL_ROUTES, ids=[name for _, name in THREAD_POOL_ROUTES]
)
def test_route_is_a_thread_pool_handler(module, name):
    assert not inspect.iscoroutinefunction(getattr(module, name))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(results_route.settings, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(story_route, "_stories", {})
    results_route._results_cache.clear()
    application = FastAPI()
    application.include_router(results_route.router, prefix="/api/results")
    application.include_router(stacks_route.router, prefix="/api/stacks")
    application.include_router(story_route.router, prefix="/api/story")
    application.include_router(export_route.router, prefix="/api/export")

    @application.get("/ping")
    async def ping():
        return {"ok": True}

    yield application
    results_route._results_cache.clear()


def _hold(monkeypatch, module, helper):
    """Make ``module.helper`` wait on an event, then run the real helper."""
    real = getattr(module, helper)
    entered, release = threading.Event(), threading.Event()

    def held(*args, **kwargs):
        entered.set()
        release.wait(timeout=120)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, helper, held)
    return entered, release


def _answers_while_held(app, entered, release, send):
    """Send the slow request, ping while it is held, then let it finish."""
    with TestClient(app) as client:
        slow = {}
        worker = threading.Thread(target=lambda: slow.update(response=send(client)), daemon=True)
        worker.start()
        try:
            assert entered.wait(timeout=30), "the slow request never reached its helper"
            pinged = {}
            pinger = threading.Thread(
                target=lambda: pinged.update(response=client.get("/ping")), daemon=True
            )
            pinger.start()
            pinger.join(timeout=10)
            assert pinged.get("response") is not None, "the server stopped answering"
            assert pinged["response"].status_code == 200
            assert "response" not in slow, "the slow request finished before it was released"
        finally:
            release.set()
        worker.join(timeout=120)
    assert "response" in slow
    return slow["response"]


def test_a_slow_pdp_leaves_the_server_answering(app, monkeypatch):
    entered, release = _hold(monkeypatch, results_route, "_load_results")
    response = _answers_while_held(
        app,
        entered,
        release,
        lambda client: client.get("/api/results/missing-job/pdp/wf1", params={"variable": "x1"}),
    )
    assert response.status_code == 404
    assert "Results not found for job missing-job" in response.json()["detail"]


def test_a_slow_stack_prediction_leaves_the_server_answering(app, monkeypatch):
    entered, release = _hold(monkeypatch, stacks_route, "_get_stack")
    response = _answers_while_held(
        app,
        entered,
        release,
        lambda client: client.post(
            "/api/stacks/predict", json={"stack_id": "no-such-stack", "data_file_id": "d1"}
        ),
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Stack not found: no-such-stack"


def test_a_slow_story_from_job_leaves_the_server_answering(app, monkeypatch):
    entered, release = _hold(monkeypatch, story_route, "_load_results")
    response = _answers_while_held(
        app,
        entered,
        release,
        lambda client: client.post("/api/story/create-from-job", json={"job_id": "missing-job"}),
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "Results not found for job missing-job."


def test_a_slow_sql_export_leaves_the_server_answering(app, monkeypatch):
    entered, release = _hold(monkeypatch, export_route, "_load_fitted_workflow")
    response = _answers_while_held(
        app,
        entered,
        release,
        lambda client: client.post("/api/export/sql", json={"job_id": "missing-job"}),
    )
    assert response.status_code == 404
    assert response.json()["detail"] == "No fitted workflow for job missing-job"


def test_concurrent_stack_creates_and_listing_stay_consistent(app, tmp_path):
    """Stack routes share ``_stacks`` across thread-pool workers."""
    (tmp_path / "job-a.json").write_text("{}")
    saved = dict(stacks_route._stacks)
    stacks_route._stacks.clear()
    try:
        with TestClient(app) as client:
            body = {"candidates": [{"results_id": "job-a"}], "config": {}}
            created, listings, errors = [], [], []

            def create():
                for _ in range(25):
                    response = client.post("/api/stacks/create", json=body)
                    if response.status_code != 200:
                        errors.append(response.text)
                    created.append(response.json()["stack_id"])

            def listing():
                for _ in range(25):
                    response = client.get("/api/stacks/list")
                    if response.status_code != 200:
                        errors.append(response.text)
                    listings.append(len(response.json()))

            threads = [threading.Thread(target=create) for _ in range(3)]
            threads += [threading.Thread(target=listing) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
            assert errors == []
            final = client.get("/api/stacks/list").json()
        assert sorted(item["stack_id"] for item in final) == sorted(created)
        assert len(created) == 75
    finally:
        stacks_route._stacks.clear()
        stacks_route._stacks.update(saved)


def test_concurrent_image_exports_leave_the_working_directory_alone(app, monkeypatch):
    """``export_chart`` runs in a worker thread, so it must not ``os.chdir``.

    The png/svg branch used to switch the process-wide cwd to the temp dir and
    back. Two overlapping exports interleaved the save/restore and left the
    server in the temp dir, where the relative ``RESULTS_DIR``/``UPLOAD_DIR``
    no longer resolve. Here two renders overlap (the second starts while the
    first is held), and the cwd seen inside each render, by the test thread
    during the renders, and after both must equal the starting cwd.
    """
    import os

    import plotly.graph_objects as go
    import plotly.io as pio

    start = os.getcwd()
    monkeypatch.setattr(export_route, "_load_results", lambda job_id: {})
    monkeypatch.setitem(
        export_route.CHART_GENERATORS, "forecast", lambda results, **kwargs: go.Figure()
    )

    seen = []
    first_in, second_in, release = threading.Event(), threading.Event(), threading.Event()
    calls = []
    lock = threading.Lock()

    def held_to_image(fig, **kwargs):
        with lock:
            calls.append(None)
            order = len(calls)
        seen.append(os.getcwd())
        (first_in if order == 1 else second_in).set()
        release.wait(timeout=60)
        seen.append(os.getcwd())
        return b"<svg/>" if kwargs.get("format") == "svg" else b"\x89PNG"

    monkeypatch.setattr(pio, "to_image", held_to_image)

    with TestClient(app) as client:
        responses = {}

        def send(key, fmt):
            responses[key] = client.post(
                "/api/export/chart",
                json={"chart_type": "forecast", "job_id": "job-a", "format": fmt},
            )

        first = threading.Thread(target=send, args=("png", "png"), daemon=True)
        second = threading.Thread(target=send, args=("svg", "svg"), daemon=True)
        first.start()
        assert first_in.wait(timeout=30)
        second.start()
        assert second_in.wait(timeout=30), "the second export did not run alongside the first"
        mid_render = os.getcwd()
        release.set()
        first.join(timeout=60)
        second.join(timeout=60)

    assert responses["png"].status_code == 200
    assert responses["png"].headers["content-type"] == "image/png"
    assert responses["svg"].status_code == 200
    assert responses["svg"].headers["content-type"] == "image/svg+xml"
    assert mid_render == start
    assert seen and all(cwd == start for cwd in seen), seen
    assert os.getcwd() == start
