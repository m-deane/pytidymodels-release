"""The SHAP routes say why a run has no SHAP values.

The 404 detail is shown verbatim in the Model Details SHAP card, so it must
name the real cause (the shap package missing on the server, SHAP not
requested, or the recorded per-model failure), never "Enable SHAP
computation" for a run that had SHAP enabled.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from api.routes import interpret  # noqa: E402
from services import shap_availability  # noqa: E402

OLD_ADVICE = "Enable SHAP computation"


def _detail(results: dict, model_id: str | None = None, group: str | None = None) -> str:
    with pytest.raises(HTTPException) as caught:
        interpret._extract_shap_data(results, model_id=model_id, group=group)
    assert caught.value.status_code == 404
    return str(caught.value.detail)


def test_recorded_reason_is_reported():
    results = {
        "shap_values": None,
        "metadata": {
            "shap_status": {
                "requested": True,
                "generated": False,
                "reason": shap_availability.SHAP_NOT_INSTALLED_REASON,
                "failures": {},
            }
        },
    }
    detail = _detail(results, model_id="formula_1_linear_reg")
    assert detail == shap_availability.SHAP_NOT_INSTALLED_REASON
    assert "pip install shap" in detail
    assert OLD_ADVICE not in detail


def test_not_requested_says_so():
    results = {
        "shap_values": None,
        "metadata": {
            "shap_status": {"requested": False, "generated": False, "reason": None, "failures": {}}
        },
    }
    detail = _detail(results)
    assert detail == shap_availability.SHAP_NOT_REQUESTED_REASON
    assert OLD_ADVICE not in detail


def test_saved_run_without_status_reports_missing_package(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "shap":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    # A run persisted before shap_status existed: only the legacy flag.
    results = {"shap_values": [], "metadata": {"shap_generated": False}}
    detail = _detail(results, model_id="formula_1_linear_reg")
    assert detail == shap_availability.SHAP_NOT_INSTALLED_REASON
    assert OLD_ADVICE not in detail


def test_per_model_failure_is_appended_to_the_filtered_detail():
    results = {
        "shap_values": [
            {
                "observation_id": 0,
                "variable": "brent",
                "shap_value": 0.4,
                "feature_value": 61.2,
                "base_value": 12.0,
                "model_id": "formula_1_linear_reg",
                "wflow_id": "formula_1_linear_reg",
            }
        ],
        "metadata": {
            "shap_status": {
                "requested": True,
                "generated": True,
                "reason": None,
                "failures": {
                    "formula_1_arima_reg": "raw-path time-series engines are not supported"
                },
            }
        },
    }
    detail = _detail(results, model_id="formula_1_arima_reg")
    assert "No SHAP values found for model 'formula_1_arima_reg'" in detail
    assert "SHAP failed for this model: raw-path time-series engines are not supported" in detail
    assert OLD_ADVICE not in detail


def test_interactions_route_passes_the_real_reason_through(tmp_path, monkeypatch):
    from config import settings

    job_id = "5b0f3a9e-2c71-4e55-8d0e-0c1f2a3b4c5d"
    payload = {
        "shap_values": None,
        "metadata": {
            "shap_status": {
                "requested": True,
                "generated": False,
                "reason": shap_availability.SHAP_NOT_INSTALLED_REASON,
                "failures": {},
            }
        },
    }
    (tmp_path / f"{job_id}.json").write_text(json.dumps(payload))
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)

    request = interpret.ShapRequest(workflow_id=job_id, model_id="formula_1_linear_reg")
    with pytest.raises(HTTPException) as caught:
        asyncio.run(interpret.get_shap_interactions(request))
    assert caught.value.status_code == 404
    assert caught.value.detail == shap_availability.SHAP_NOT_INSTALLED_REASON


def test_results_shap_route_reports_the_real_reason(tmp_path, monkeypatch):
    from api.routes import results as results_routes
    from config import settings

    job_id = "7c2e4b1a-9d3f-4a60-b2e1-1d2e3f4a5b6c"
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [],
        "shap_values": None,
        "metadata": {
            "shap_status": {
                "requested": True,
                "generated": False,
                "reason": shap_availability.SHAP_NOT_INSTALLED_REASON,
                "failures": {},
            }
        },
    }
    (tmp_path / f"{job_id}.json").write_text(json.dumps(payload))
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    results_routes._results_cache.pop(job_id, None)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(results_routes.get_shap_values(job_id, "formula_1_linear_reg"))
    assert caught.value.status_code == 404
    assert caught.value.detail == shap_availability.SHAP_NOT_INSTALLED_REASON
    results_routes._results_cache.pop(job_id, None)
