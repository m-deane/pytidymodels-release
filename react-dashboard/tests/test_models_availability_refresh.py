"""GET /api/models/availability?refresh=true clears the engine-import scan cache."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402
from api.routes import models as models_mod  # noqa: E402

client = TestClient(app)


def _spy(monkeypatch):
    real = importlib.util.find_spec
    calls = []

    def spy(name, *a, **k):
        calls.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", spy)
    return calls


def test_default_uses_cached_scan_and_refresh_rescans(monkeypatch):
    client.get("/api/models/availability")  # warm the cache
    calls = _spy(monkeypatch)

    client.get("/api/models/availability")
    assert "py_parsnip" not in calls  # scan cached: in-repo module lookup not redone

    calls.clear()
    client.get("/api/models/availability?refresh=true")
    assert "py_parsnip" in calls  # scan re-ran


def test_refresh_sees_package_installed_after_cache_warm(monkeypatch):
    real = importlib.util.find_spec
    state = {"installed": False}

    def fake(name, *a, **k):
        if name == "xgboost" and not state["installed"]:
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", fake)
    first = client.get("/api/models/availability?refresh=true").json()
    assert "xgboost" in first["arima_boost"]["missing_packages"]

    state["installed"] = True
    second = client.get("/api/models/availability?refresh=true").json()
    assert "xgboost" not in second["arima_boost"]["missing_packages"]


def test_refresh_clears_cache_and_invalidates_finders(monkeypatch):
    cleared = []
    monkeypatch.setattr(
        models_mod._engine_third_party_imports, "cache_clear", lambda: cleared.append(1)
    )
    invalidated = []
    monkeypatch.setattr(models_mod.importlib, "invalidate_caches", lambda: invalidated.append(1))
    client.get("/api/models/availability")
    assert not cleared and not invalidated
    client.get("/api/models/availability?refresh=true")
    assert cleared and invalidated
