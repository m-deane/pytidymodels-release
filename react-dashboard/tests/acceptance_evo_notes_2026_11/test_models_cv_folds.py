"""M4: the Model Details "CV Folds" view must find the genuine per-fold series.

The view asks ``GET /api/results/{job}/leaderboard`` for the row of the model
that is selected, matching on ``model_id`` (and ``group``), and draws that
row's ``cvTrajectory``. Two things keep it empty today:

* Standard (ungrouped) fit: outputs, coefficients and test stats carry the bare
  workflow id (``formula_1_linear_reg``) while the persisted ``cv_fold_metrics``
  carry ``"formula_1_linear_reg | linear_reg"``. The selected model never has a
  per-fold leaderboard row, so the view says "No cross-validation folds".
* Global fit: ``fit_global_resamples`` returns long-format fold rows with a
  ``fold`` column (no ``.resample``). The fold collector treats that as the
  wide shape and ``melt`` fails, so no fold rows are persisted at all.

Real repo data: ``_md/__data/refinery_margins.csv`` (row-filtered by country,
values untouched). The executor is the one ``/api/workflow/run`` calls.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import (  # noqa: E402
    WorkflowExecutor,
    _collect_fold_level_metrics_safe,
)

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)


def _walk_forward_config(group: str | None = None, fit_mode: str = "standard") -> dict:
    """The payload the UI sends with walk-forward validation switched on."""
    roles = {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS}
    if group:
        roles["group"] = group
    return {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": [
            {
                "name": "Linear Regression",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode, "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {
            "type": "time_series_cv",
            "enabled": True,
            "include_cv_metrics": False,
            "initial": 60,
            "assess": 12,
            "skip": 12,
            "slices": 4,
            "cumulative": True,
        },
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


JOB_ID = "0a7c4e5e-4b1f-4d43-9c55-acce97a0c4f4"


def _run(tmp_path: Path, frame: pd.DataFrame, config: dict) -> dict:
    """Execute, persist, and read back the JSON the result routes serve."""
    path = tmp_path / "refinery.csv"
    frame.to_csv(path, index=False)
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    saved = executor.save_results(executor.execute(), JOB_ID)
    return json.loads(Path(saved).read_text())


def test_standard_fit_fold_rows_use_the_model_id_the_outputs_use(tmp_path):
    raw = pd.read_csv(DATA)
    algeria = raw[raw["country"] == "Algeria"].drop(columns=["country"]).reset_index(drop=True)

    results = _run(tmp_path, algeria, _walk_forward_config())

    fold_rows = results.get("cv_fold_metrics") or []
    assert fold_rows, "walk-forward CV ran but no per-fold rows were persisted"
    output_ids = {o["model_id"] for o in results["outputs"]}
    fold_ids = {r["model_id"] for r in fold_rows}
    assert fold_ids <= output_ids, (
        f"per-fold rows are keyed {sorted(fold_ids)} but the model the user selects "
        f"is keyed {sorted(output_ids)}, so the CV Folds view finds no series"
    )


def test_standard_fit_leaderboard_has_a_per_fold_row_for_the_selected_model(tmp_path, monkeypatch):
    from api.routes import results as results_routes
    from config import settings

    raw = pd.read_csv(DATA)
    algeria = raw[raw["country"] == "Algeria"].drop(columns=["country"]).reset_index(drop=True)
    results = _run(tmp_path, algeria, _walk_forward_config())

    # The route's own loader reads the file this run persisted.
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    results_routes._results_cache.pop(JOB_ID, None)
    board = asyncio.run(results_routes.get_leaderboard(JOB_ID, primary_metric="cv_rmse"))

    selected = sorted({o["model_id"] for o in results["outputs"]})
    assert selected == ["formula_1_linear_reg"]
    # Same matching rule as ModelDetailsTab: model_id equal, ungrouped row.
    candidates = [
        row
        for row in board.rows
        if row.model_id == selected[0] and (not row.group or row.group == "global")
    ]
    assert any(row.cvTrajectoryStatus == "per_fold" and row.cvTrajectory for row in candidates), [
        (row.model_id, row.group, row.cvTrajectoryStatus) for row in board.rows
    ]


def test_global_fit_fold_metrics_are_collected():
    from py_parsnip import linear_reg
    from py_rsample import time_series_global_cv
    from py_workflows import workflow
    from py_workflowsets import WorkflowSet

    raw = pd.read_csv(DATA, parse_dates=["date"])
    panel = raw[raw["country"].isin(["Algeria", "Denmark"])].reset_index(drop=True)
    panel = panel[["date", "country", "refinery_kbd", *PREDICTORS]]

    # Splits on the full panel, one equivalent CV object per country: the
    # resample design fit_global_resamples is built for.
    per_group_cv = time_series_global_cv(
        panel,
        group_col="country",
        date_column="date",
        initial=120,
        assess=24,
        skip=24,
        slice_limit=4,
        cumulative=True,
    )

    wf = workflow().add_formula(FORMULA).add_model(linear_reg().set_engine("sklearn"))
    wf_set = WorkflowSet.from_workflows([wf])
    cv_results = wf_set.fit_global_resamples(
        data=panel, resamples=per_group_cv, group_col="country"
    )

    folds = _collect_fold_level_metrics_safe(cv_results)
    assert folds is not None and len(folds) > 0, "no per-fold rows from a global CV run"
    rmse = folds[folds["metric"] == "rmse"]
    assert set(rmse["group"]) == {"Algeria", "Denmark"}
    assert rmse.groupby("group")["fold"].nunique().min() >= 2
