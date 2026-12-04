"""S1: DELETE /api/models/saved/{id} must never delete SAVED_MODELS_DIR itself."""

import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from api.routes import models as models_routes  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    saved = tmp_path / "saved_models"
    saved.mkdir()
    (saved / "sibling_a").mkdir()
    (saved / "sibling_a" / "results.json").write_text("{}")
    (saved / "sibling_b").mkdir()
    monkeypatch.setattr(models_routes, "SAVED_MODELS_DIR", saved)
    app = FastAPI()
    app.include_router(models_routes.router, prefix="/api/models")
    return TestClient(app), saved


@pytest.mark.parametrize("bad", ["%2E", "%2E%2E", "a%2Fb", "a%5Cb"])
def test_dot_and_traversal_ids_rejected(env, bad):
    client, saved = env
    resp = client.delete(f"/api/models/saved/{bad}")
    # An encoded "/" never matches the {model_id} route (404); the rest hit the guard.
    allowed = (400, 404) if "%2F" in bad else (400,)
    assert resp.status_code in allowed, resp.text
    assert saved.is_dir()
    assert (saved / "sibling_a" / "results.json").exists()
    assert (saved / "sibling_b").is_dir()


def test_real_child_still_deletes(env):
    client, saved = env
    resp = client.delete("/api/models/saved/sibling_a")
    assert resp.status_code == 200
    assert not (saved / "sibling_a").exists()
    assert (saved / "sibling_b").is_dir()


def test_missing_child_is_404(env):
    client, _ = env
    assert client.delete("/api/models/saved/nope").status_code == 404


def test_load_rejects_dot(env):
    client, saved = env
    assert client.post("/api/models/load", json={"model_id": "."}).status_code == 400
    assert saved.is_dir()
