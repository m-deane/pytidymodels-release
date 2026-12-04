"""End-to-end: a TS-CV-configured selection step runs through the REAL executor
execute() on real data, yielding finite metrics (2026-06-24).

Proves the windowing isn't just stored on the step — a fully TS-CV-configured
step_select_permutation (cv_type/cv_folds/cv_initial/cv_assess/cv_skip/cv_window)
runs over real monthly data, selects features on windowed CV folds, and the
downstream linear_reg fit produces a finite, non-negative train RMSE.

Data: _md/__data/preem.csv (57 monthly rows: date + 8 numeric predictors +
target). The selection step runs on the RAW predictors (no preceding NaN-
introducing step), so the executor's auto-appended trailing step_naomit does not
interact with it. preem has only 57 rows, so SMALL windows (cv_initial=24,
cv_assess=8) keep WindowedTimeSeriesSplit yielding >=1 fold.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

TESTS_DIR = Path(__file__).parent
DASHBOARD_DIR = TESTS_DIR.parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
REPO_ROOT = DASHBOARD_DIR.parent
PREEM_CSV = REPO_ROOT / "_md" / "__data" / "preem.csv"

sys.path.insert(0, str(BACKEND_DIR))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _config():
    return {
        "column_roles": {"target": "target", "date": "date"},
        "recipes": [
            {
                "name": "permsel_tscv",
                "formula": "target ~ .",
                "steps": [
                    {
                        "type": "step_select_permutation",
                        "columns": {"selector": "all_numeric_predictors"},
                        "params": {
                            "outcome": "target",
                            "top_n": 3,
                            "n_repeats": 3,
                            "cv_type": "timeseries",
                            "cv_folds": 3,
                            "cv_initial": 24,  # first train window = 24 rows
                            "cv_assess": 8,  # 8-row test window
                            "cv_skip": 4,  # stride = assess + skip = 12
                            "cv_window": "rolling",
                        },
                        "enabled": True,
                    }
                ],
            }
        ],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


@pytest.mark.skipif(not PREEM_CSV.exists(), reason="preem.csv not available")
def test_tscv_permutation_selection_runs_with_finite_metrics():
    results_dir = Path(tempfile.mkdtemp())
    result = WorkflowExecutor(
        data_path=str(PREEM_CSV), config=_config(), results_dir=results_dir
    ).execute()

    assert result["status"] == "completed", (
        f"execute() did not complete: {result.get('workflow_errors')}"
    )
    assert result.get("workflow_errors") in ([], None), result.get("workflow_errors")

    # from_cross assigns positional recipe_1_<model> ids.
    wfid = "recipe_1_linear_reg"
    rows = [
        r
        for r in result["stats"]
        if r.get("wflow_id") == wfid
        and str(r.get("metric")).lower() == "rmse"
        and str(r.get("split", "train")).lower() == "train"
    ]
    assert rows, (
        f"no train rmse row for {wfid}; available wflow_ids="
        f"{sorted({r.get('wflow_id') for r in result['stats']})}"
    )
    val = float(rows[0]["value"])
    assert np.isfinite(val) and val >= 0, f"train RMSE not finite/non-negative: {val}"
