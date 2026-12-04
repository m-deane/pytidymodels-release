"""M6: the Model Details SHAP view must either draw SHAP values or say why not.

The UI always sends ``execution.generate_shap = true``. The executor skips SHAP
with only a log line when the ``shap`` package cannot be imported (it is not in
the dashboard Space image nor in the dev venv), and ``/api/interpret/shap/*``
then answers "No SHAP values available. Enable SHAP computation during workflow
execution." The user cannot act on that: SHAP was enabled. The SHAP card shows
the detail verbatim.

Passing state: the run carries SHAP values (the summary route returns them), or
the route's 404 names the missing ``shap`` package instead of asking the user to
enable something that was already on.

Real repo data: ``_md/__data/refinery_margins.csv`` (Algeria rows, values
untouched), run through the executor ``/api/workflow/run`` uses.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
JOB_ID = "6d1f0b7e-3c2a-4f0e-9a51-acce97a0c406"


def _shap_run(tmp_path: Path) -> None:
    raw = pd.read_csv(DATA)
    algeria = raw[raw["country"] == "Algeria"].drop(columns=["country"]).reset_index(drop=True)
    path = tmp_path / "refinery.csv"
    algeria.to_csv(path, index=False)
    config = {
        "column_roles": {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {"name": "base", "formula": "refinery_kbd ~ " + " + ".join(PREDICTORS), "steps": []}
        ],
        "models": [
            {
                "name": "Linear Regression",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        # What workflowExecutionService.ts sends for every run.
        "execution": {"n_jobs": 1, "generate_shap": True, "random_seed": 1},
    }
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    executor.save_results(executor.execute(), JOB_ID)


def test_shap_view_gets_values_or_the_real_reason(tmp_path, monkeypatch):
    from api.routes import interpret
    from config import settings

    _shap_run(tmp_path)
    persisted = json.loads((tmp_path / f"{JOB_ID}.json").read_text())
    model_ids = sorted({o["model_id"] for o in persisted["outputs"]})
    assert model_ids == ["formula_1_linear_reg"]

    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    request = interpret.ShapRequest(workflow_id=JOB_ID, model_id=model_ids[0])
    try:
        summary = asyncio.run(interpret.get_shap_summary(request))
    except HTTPException as exc:
        detail = str(exc.detail)
        assert (
            "Enable SHAP computation" not in detail
        ), f"SHAP was requested (generate_shap=true) but the user is told to enable it: {detail!r}"
        assert (
            "shap" in detail.lower() and "install" in detail.lower()
        ), f"the 404 does not name the missing shap package: {detail!r}"
        return
    assert set(summary.feature_names) == set(PREDICTORS)
    assert len(summary.values) > 0
