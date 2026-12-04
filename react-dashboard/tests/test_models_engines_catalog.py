"""Regression: GET /api/models/{type}/engines must not silently drop a
model's own declared engines when they're missing from the ENGINES catalog
dict.

Bug: list_engines() did `[ENGINES[e] for e in model.engines if e in ENGINES]`,
so any engine name present in a ModelDefinition's engines/default_engine but
absent from the separate ENGINES dict was dropped with no warning. Six model
types were affected: arima_boost (missing its own default_engine
hybrid_auto_arima_xgboost), lm_gam (its sole engine hybrid_lm_gam, so the
list came back empty), and the four causal meta-learners tlearner_reg /
slearner_reg / xlearner_reg / rlearner_reg (engine py_causal, also empty).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

client = TestClient(app)


def test_arima_boost_engines_include_default_engine():
    from api.routes.models import MODEL_DEFINITIONS

    resp = client.get("/api/models/arima_boost/engines")
    assert resp.status_code == 200
    names = {e["name"] for e in resp.json()}

    model = MODEL_DEFINITIONS["arima_boost"]
    assert set(model.engines) == names, "engines list must match ModelDefinition.engines exactly"
    assert model.default_engine in names, "the model's stated default_engine must be resolvable"
    assert "hybrid_auto_arima_xgboost" in names


def test_lm_gam_engines_not_empty():
    resp = client.get("/api/models/lm_gam/engines")
    assert resp.status_code == 200
    names = {e["name"] for e in resp.json()}
    assert names == {"hybrid_lm_gam"}


@pytest.mark.parametrize(
    "model_type",
    ["tlearner_reg", "slearner_reg", "xlearner_reg", "rlearner_reg"],
)
def test_causal_meta_learner_engines_not_empty(model_type):
    resp = client.get(f"/api/models/{model_type}/engines")
    assert resp.status_code == 200
    names = {e["name"] for e in resp.json()}
    assert names == {"py_causal"}


def test_all_model_engines_resolvable_from_catalog():
    """No model type's engines/default_engine may silently vanish."""
    from api.routes.models import MODEL_DEFINITIONS

    for model_type, model in MODEL_DEFINITIONS.items():
        resp = client.get(f"/api/models/{model_type}/engines")
        assert resp.status_code == 200
        names = {e["name"] for e in resp.json()}
        assert names == set(model.engines), (
            f"{model_type}: /engines returned {sorted(names)}, "
            f"expected {sorted(model.engines)}"
        )
        assert model.default_engine in names, (
            f"{model_type}: default_engine '{model.default_engine}' not present "
            f"in /engines output"
        )


def test_rule_fit_lists_both_engines_with_descriptions():
    resp = client.get("/api/models/rule_fit/engines")
    assert resp.status_code == 200
    engines = {e["name"]: e for e in resp.json()}
    assert set(engines) == {"imodels", "xrf"}
    for info in engines.values():
        assert info["description"].strip()
    assert engines["xrf"]["package"] == "xgboost"
