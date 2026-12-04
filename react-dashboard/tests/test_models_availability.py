"""GET /api/models/availability reports, per model, whether an engine's Python
packages import in THIS runtime (importlib.util.find_spec, no heavy imports)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)


def _payload():
    resp = client.get("/api/models/availability")
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_every_model_has_an_availability_entry():
    from api.routes.models import MODEL_DEFINITIONS

    data = _payload()
    assert set(data) == set(MODEL_DEFINITIONS)
    for entry in data.values():
        assert isinstance(entry["available"], bool)
        assert isinstance(entry["missing_packages"], list)


def test_availability_matches_find_spec_at_runtime():
    # sklearn is a hard dependency of the dashboard image; the rule must agree
    # with find_spec rather than a hardcoded list.
    data = _payload()
    assert importlib.util.find_spec("sklearn") is not None
    assert data["rand_forest"]["available"] is True
    assert data["rand_forest"]["missing_packages"] == []


def test_missing_package_is_reported_by_name(monkeypatch):
    from api.routes import models as models_mod

    real = importlib.util.find_spec

    def fake(name, *a, **k):
        if name in ("imodels", "xgboost"):
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", fake)
    # rule_fit has two engines (imodels, xrf/xgboost): it is unavailable only when both
    # of their packages are missing, and each engine reports its own package.
    entry = client.get("/api/models/availability").json()["rule_fit"]
    assert entry["available"] is False
    assert sorted(entry["missing_packages"]) == ["imodels", "xgboost"]
    assert entry["engines"]["imodels"] == {"available": False, "missing_packages": ["imodels"]}
    assert entry["engines"]["xrf"] == {"available": False, "missing_packages": ["xgboost"]}


def test_rule_fit_stays_available_when_only_imodels_is_missing(monkeypatch):
    from api.routes import models as models_mod

    real = importlib.util.find_spec

    def fake(name, *a, **k):
        if name == "imodels":
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", fake)
    entry = client.get("/api/models/availability").json()["rule_fit"]
    assert entry["available"] is True
    assert entry["engines"]["imodels"]["available"] is False
    assert entry["engines"]["xrf"]["available"] is True


def test_model_stays_available_when_one_of_several_engines_imports(monkeypatch):
    from api.routes import models as models_mod

    real = importlib.util.find_spec

    def fake(name, *a, **k):
        if name == "pymc":
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", fake)
    entry = client.get("/api/models/availability").json()["linear_reg"]
    assert entry["available"] is True  # sklearn / statsmodels still import
    assert entry["engines"]["pymc"]["available"] is False
    assert entry["engines"]["pymc"]["missing_packages"] == ["pymc"]


def test_pip_names_map_to_import_names(monkeypatch):
    from api.routes import models as models_mod

    seen = []
    real = importlib.util.find_spec

    def spy(name, *a, **k):
        seen.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", spy)
    client.get("/api/models/availability")
    assert "sklearn" in seen and "scikit-learn" not in seen
    assert "pyearth" in seen and "sklearn-contrib-py-earth" not in seen


def test_availability_route_not_shadowed_by_model_type_route():
    assert client.get("/api/models/availability").json() != {
        "detail": "Model type 'availability' not found"
    }
