"""K9: the Compare > Backtest sub-tab on the GDIST synthetic as-of dataset.

Data: ``_md/__data/generate_gdist_fvm_synthetic.py`` (GOE_NW, monthly means)
turned into a two-revision vintage table with an ``as_of_date`` column, the
same construction as ``services.asof_signal_service.build_vintage_table``.
The workflow is fitted on the Data tab's as-of snapshot by the executor
``/api/workflow/run`` uses; its fitted pickle is persisted the same way.

The backtest request is the one ``BacktestTab.handleRunBacktest`` sends with
its defaults and the vintage column set to ``as_of_date``:
``workflow_id`` = the job, ``data_file_id`` = the uploaded vintage table,
``vintage_cv`` = {vintage_col, date_col, initial/assess = "<horizon> months",
skip = "<gap> months", vintage_selection, slice_limit} (no ``lag``), and the
Data tab's ``as_of`` snapshot.

A usable backtest completes and reports finite average fold metrics.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import execute_workflow_sync  # noqa: E402

GENERATOR = REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py"
TARGET = "target_gasoil_spread_m2m3"
FEATURES = ["brent", "diesel_crack", "crude_inventory_days", "refinery_utilization", "demand_index"]
AS_OF = {"vintage_column": "as_of_date", "as_of_date": "2023-12-31", "selection": "latest"}
FILE_ID = "8e1f6a52-3c4d-4b7e-a9f0-2d5c7b1e6f34"
JOB_ID = "c4a9e2d1-6b3f-4e8a-b5c7-1f0d9e2a3b46"


def _gdist_vintage_table() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("gdist_gen", GENERATOR)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    from py_backtest.vintage_utils import create_vintage_data

    daily = gen.generate_synthetic_data(
        n_samples=1461, random_seed=42, n_groups=2, start_date="2020-01-01"
    )
    d = daily[daily["group"] == "GOE_NW"].copy()
    d["date"] = d["date"].dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby("date")[FEATURES + [TARGET]].mean().reset_index()
    table = create_vintage_data(
        monthly,
        date_column="date",
        n_revisions=2,
        revision_std=0.02,
        revision_lag="1 month",
        seed=42,
    )
    table["as_of_date"] = table["as_of_date"] + pd.DateOffset(months=1)
    return table.sort_values(["date", "as_of_date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted_job(tmp_path_factory):
    """Upload dir with the vintage table + results dir with the fitted job."""
    upload_dir = tmp_path_factory.mktemp("uploads")
    results_dir = tmp_path_factory.mktemp("results")
    table = _gdist_vintage_table()
    assert table["as_of_date"].nunique() > table["date"].nunique() / 2
    data_path = upload_dir / f"{FILE_ID}.csv"
    table.to_csv(data_path, index=False)

    config = {
        "column_roles": {"target": TARGET, "date": "date", "predictors": FEATURES},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": f"{TARGET} ~ {' + '.join(FEATURES)}", "steps": []}],
        "models": [
            {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        "as_of": AS_OF,
    }
    execute_workflow_sync(str(data_path), config, results_dir, JOB_ID)
    assert (results_dir / f"{JOB_ID}_fitted.pkl").exists()
    return upload_dir, results_dir


def _tab_request(horizon: int = 12, gap: int = 0, n_vintages: int = 5):
    """The body BacktestTab.handleRunBacktest posts (defaults; vintage column typed)."""
    from api.routes.backtest import BacktestRunRequest

    return BacktestRunRequest(
        data_file_id=FILE_ID,
        workflow_id=JOB_ID,
        vintage_cv={
            "vintage_col": "as_of_date",
            "date_col": "date",
            "initial": f"{horizon} months",
            "assess": f"{horizon} months",
            "skip": f"{gap} months",
            "vintage_selection": "latest",
            "slice_limit": n_vintages,
        },
        as_of=AS_OF,
    )


def test_backtest_tab_request_completes_with_finite_fold_metrics(fitted_job, monkeypatch):
    from api.routes import backtest as backtest_routes
    from api.routes import data as data_routes
    from config import settings

    upload_dir, results_dir = fitted_job
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    data_routes._data_cache.pop(FILE_ID, None)

    run = asyncio.run(backtest_routes.run_backtest(_tab_request()))
    assert run.status == "completed", f"status={run.status} error={run.error}"

    metrics = asyncio.run(backtest_routes.get_backtest_results(run.backtest_id))
    errors = [f.get("error") for f in metrics.fold_metrics if f.get("error")]
    assert not errors, f"every fold must fit and predict; fold errors: {errors}"
    rmse = metrics.average_metrics.get("rmse")
    assert rmse is not None and math.isfinite(rmse), metrics.average_metrics
