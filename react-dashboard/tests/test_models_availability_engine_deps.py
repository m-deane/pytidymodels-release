"""Hybrid and causal engines are in-repo, but their third-party imports are not.

GET /api/models/availability must derive each in-repo engine's real dependencies
from the engine module source (AST import scan, no heavy imports) and report the
model unavailable when any of them is missing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)


def _absent(monkeypatch, *names):
    from api.routes import models as models_mod

    real = importlib.util.find_spec

    def fake(name, *a, **k):
        if name in names:
            return None
        return real(name, *a, **k)

    monkeypatch.setattr(models_mod.importlib.util, "find_spec", fake)


def _entry(model):
    return client.get("/api/models/availability").json()[model]


def test_arima_boost_reports_xgboost_missing(monkeypatch):
    _absent(monkeypatch, "xgboost")
    entry = _entry("arima_boost")
    assert entry["available"] is False
    assert "xgboost" in entry["missing_packages"]
    assert entry["engines"]["hybrid_arima_xgboost"] == {
        "available": False,
        "missing_packages": ["xgboost"],
    }


def test_causal_forest_reports_econml_missing(monkeypatch):
    _absent(monkeypatch, "econml")
    entry = _entry("causal_forest")
    assert entry["available"] is False
    assert "econml" in entry["missing_packages"]


def test_slearner_stays_available_with_only_sklearn(monkeypatch):
    _absent(monkeypatch, "xgboost", "lightgbm", "catboost", "econml", "pmdarima", "prophet", "pygam")
    entry = _entry("slearner_reg")
    assert entry["available"] is True
    assert entry["missing_packages"] == []


def test_slearner_unavailable_without_sklearn(monkeypatch):
    _absent(monkeypatch, "sklearn")
    entry = _entry("slearner_reg")
    assert entry["available"] is False
    assert entry["missing_packages"] == ["scikit-learn"]


def test_requirements_come_from_module_source_not_a_table(monkeypatch):
    from api.routes import models as models_mod

    deps = models_mod._engine_third_party_imports("hybrid_lm_lightgbm")
    assert "lightgbm" in deps and "sklearn" in deps
    assert "xgboost" not in deps
    # transitive in-repo engine helper: pygam arrives via pygam_gam
    assert "pygam" in models_mod._engine_third_party_imports("hybrid_gam_xgboost")
    # stdlib and in-repo packages are never requirements
    for engine in ("hybrid_arima_xgboost", "py_causal"):
        d = models_mod._engine_third_party_imports(engine)
        assert "warnings" not in d and "typing" not in d
        assert not any(x.startswith("py_") for x in d)


def test_model_with_one_working_engine_stays_available(monkeypatch):
    _absent(monkeypatch, "lightgbm")
    entry = _entry("lm_boost")
    assert entry["available"] is True
    assert entry["engines"]["hybrid_lm_lightgbm"]["available"] is False
    assert entry["engines"]["hybrid_lm_lightgbm"]["missing_packages"] == ["lightgbm"]


def test_scan_does_not_import_heavy_packages():
    import subprocess

    code = (
        "import sys; sys.path.insert(0, %r); "
        "from api.routes import models as m; "
        "m._engine_third_party_imports('hybrid_arima_xgboost'); "
        "assert 'xgboost' not in sys.modules and 'econml' not in sys.modules"
    ) % str(backend_dir)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(backend_dir))
