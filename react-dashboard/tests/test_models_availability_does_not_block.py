"""GET /api/models/availability must not hold the event loop.

On a cold cache the route scans every engine module's imports, which took
about 8 s on the dashboard image. As an ``async def`` that scan ran on the
event loop, so ``/health`` stalled behind it and the frontend's 2 s health
check refused a workflow run with "Backend server is not available". As a
plain ``def`` FastAPI runs it in the thread pool and ``/health`` answers.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
import time
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

import httpx  # noqa: E402

from main import app  # noqa: E402
from api.routes import models as models_mod  # noqa: E402


def test_the_route_is_not_a_coroutine():
    assert not inspect.iscoroutinefunction(models_mod.model_availability)


def test_health_answers_while_a_slow_availability_scan_runs(monkeypatch):
    def slow_availability(engine):
        time.sleep(0.5)
        return {"available": True, "missing_packages": []}

    monkeypatch.setattr(models_mod, "_engine_availability", slow_availability)
    # Keep the scan to two models so the slow route lasts ~1 s per engine pair.
    two = dict(list(models_mod.MODEL_DEFINITIONS.items())[:2])
    monkeypatch.setattr(models_mod, "MODEL_DEFINITIONS", two)

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            slow = asyncio.create_task(client.get("/api/models/availability"))
            await asyncio.sleep(0.2)
            t0 = time.monotonic()
            health = await client.get("/health")
            elapsed = time.monotonic() - t0
            slow_done_first = slow.done()
            await slow
            return health.status_code, elapsed, slow_done_first

    status, elapsed, slow_done_first = asyncio.run(scenario())
    assert status == 200
    assert not slow_done_first, "/health was only served after the availability scan finished"
    assert elapsed < 0.5, f"/health waited {elapsed:.2f}s behind the availability scan"
