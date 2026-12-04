"""FEAT-SENS / FEAT-ITER / FEAT-RECON / FEAT-RESID contract tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))


def test_sensitivity_request_accepts_method_field():
    from api.routes.whatif import SensitivityRequest

    req = SensitivityRequest(
        workflow_id="job1",
        method="pfi",
        vary_feature="x",
        baseline_features={},
    )
    assert req.method == "pfi"


def test_forecast_composite_key_resolution(monkeypatch, tmp_path):
    """FEAT-RECON: nested group keys resolve in _try_forecast_from_pkl."""
    import joblib
    from config import settings

    class _FakeFit:
        def forecast(self, horizon=1, new_data=None):
            return pd.DataFrame({".pred": [1.0] * horizon, "date": list(range(horizon))})

    fitted = {"wf1__A": _FakeFit(), "wf1__B": _FakeFit(), "wf1": _FakeFit()}
    job_id = "job_recon_test"
    (tmp_path / f"{job_id}_fitted.pkl").write_bytes(b"x")

    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(joblib, "load", lambda path: fitted)

    # Avoid historical JSON load failing the path
    import api.routes.forecast as forecast_mod

    monkeypatch.setattr(
        forecast_mod,
        "_load_results",
        lambda job_id: {"outputs": []},
        raising=False,
    )
    monkeypatch.setattr(
        forecast_mod,
        "_raise_if_exog_missing",
        lambda *a, **k: None,
        raising=False,
    )

    # _raise_if_exog_missing is defined in forecast module — patch it there
    if hasattr(forecast_mod, "_raise_if_exog_missing"):
        monkeypatch.setattr(forecast_mod, "_raise_if_exog_missing", lambda *a, **k: None)

    call = forecast_mod._ForecastCall(3, None, None, None, False, False)
    result = forecast_mod._try_forecast_from_pkl(
        job_id, call, frequency="D", model_id="wf1", group="B"
    )
    assert result is not None
    assert len(result.predictions) == 3


def test_iteration_state_update_roundtrip(tmp_path):
    """The dashboard /api/iteration routes were removed; IterationState remains."""
    from py_workflows import IterationState

    metrics = pd.DataFrame(
        [
            {"wflow_id": "a", "metric": "rmse", "mean": 1.2},
            {"wflow_id": "b", "metric": "rmse", "mean": 0.8},
            {"wflow_id": "a", "metric": "mae", "mean": 0.9},
            {"wflow_id": "b", "metric": "mae", "mean": 0.7},
        ]
    )
    state = IterationState()
    state.update(metrics, primary_metric="rmse", minimize=True, top_n=2)
    assert state.current_round >= 1
    assert state.best_wflow_id == "b"
    assert "b" in state.shortlist_ids
    path = tmp_path / "iteration.json"
    state.save(path)
    loaded = IterationState.load(path)
    assert loaded.best_wflow_id == "b"
    assert "b" in loaded.shortlist_ids


def test_residuals_route_requires_nested_pkl(tmp_path, monkeypatch):
    from config import settings
    from fastapi import HTTPException

    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    from api.routes.residuals import FitResidualsRequest, fit_residuals

    with pytest.raises(HTTPException) as ei:
        fit_residuals(FitResidualsRequest(workflow_id="missing_nested"))
    assert ei.value.status_code == 422
