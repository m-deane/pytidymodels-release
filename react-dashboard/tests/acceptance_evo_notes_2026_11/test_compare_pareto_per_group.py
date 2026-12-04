"""L1: the leaderboard Pareto front must be found within each group of a nested run.

``GET /api/results/{job}/pareto`` ranks every (model, group) row of a job in
one NSGA-II sort. On a nested run the groups are different series on
different scales, so one country's models dominate another's on raw RMSE/MAE
and the second country gets no row on the front at all. The leaderboard's
"Pareto front" toggle then hides every model of that country under
"All groups", and with that country selected it silently falls back to
showing all rows, dominated ones included.

The front is a per-series question: every group with scored rows must have at
least one non-dominated (``pareto_rank == 0``) row, and ranks must be
computed only against rows of the same group.

Real repo data: ``_md/__data/refinery_margins.csv`` (Algeria + Denmark,
values untouched), executed by the same executor ``/api/workflow/run`` uses.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)
COUNTRIES = ["Algeria", "Denmark"]
METRICS = "rmse:minimize,mae:minimize,r_squared:maximize"
JOB_ID = "5d2f0c3e-7a1b-4c86-9f2e-0b6c1e4a8d10"


def _nested_config() -> dict:
    return {
        "column_roles": {
            "target": "refinery_kbd",
            "date": "date",
            "predictors": PREDICTORS,
            "group": "country",
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
            {"name": "Random Forest", "model_type": "rand_forest", "engine": "sklearn", "params": {"trees": 50}},
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "nested", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


@pytest.fixture(scope="module")
def nested_job_dir(tmp_path_factory) -> Path:
    """Run the nested job once and return the directory holding its results."""
    out = tmp_path_factory.mktemp("pareto_nested")
    raw = pd.read_csv(DATA)
    panel = raw[raw["country"].isin(COUNTRIES)].reset_index(drop=True)
    path = out / "refinery_panel.csv"
    panel.to_csv(path, index=False)
    executor = WorkflowExecutor(data_path=str(path), config=_nested_config(), results_dir=out)
    saved = executor.save_results(executor.execute(), JOB_ID)
    assert json.loads(Path(saved).read_text())["outputs"], "the nested run produced no outputs"
    return out


def _pareto_rows(results_dir: Path, monkeypatch) -> list:
    from api.routes import results as results_routes
    from config import settings

    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_routes._results_cache.pop(JOB_ID, None)
    return asyncio.run(results_routes.get_pareto(JOB_ID, metrics=METRICS))["rows"]


def _dominates(a: dict, b: dict) -> bool:
    better_or_equal = (
        a["rmse"] <= b["rmse"] and a["mae"] <= b["mae"] and a["r_squared"] >= b["r_squared"]
    )
    strictly = a["rmse"] < b["rmse"] or a["mae"] < b["mae"] or a["r_squared"] > b["r_squared"]
    return better_or_equal and strictly


def test_every_group_has_a_pareto_front_row(nested_job_dir, monkeypatch):
    rows = _pareto_rows(nested_job_dir, monkeypatch)
    groups = {r["group"] for r in rows}
    assert groups == set(COUNTRIES), rows

    on_front = {r["group"] for r in rows if r["pareto_rank"] == 0}
    missing = sorted(groups - on_front)
    assert not missing, (
        f"groups {missing} have no row on the Pareto front: ranks were computed "
        f"across series — {[(r['group'], r['model_id'], r['pareto_rank']) for r in rows]}"
    )


def test_front_membership_only_depends_on_rows_of_the_same_group(nested_job_dir, monkeypatch):
    rows = _pareto_rows(nested_job_dir, monkeypatch)
    for row in rows:
        same_group = [o for o in rows if o["group"] == row["group"] and o is not row]
        dominated_in_group = any(_dominates(o, row) for o in same_group)
        assert (row["pareto_rank"] == 0) == (not dominated_in_group), (
            row["group"],
            row["model_id"],
            row["pareto_rank"],
            dominated_in_group,
        )
    assert np.isfinite([r["rmse"] for r in rows]).all()
