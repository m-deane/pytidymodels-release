"""Order-dependent steps run within each series on a stacked panel.

Audit cluster C14: a global fit with ``step_lag`` on the outcome and no Group By
lagged down the stacked file, so on a file sorted by date then country each
row's lag read the other country's row (lag coefficient about -1). The
executor now sets ``group_by`` to the run's group column for a global or
standard fit, and ``POST /api/workflow/validate`` says so before the run.
The real executor and the real app run here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes.data import _data_cache  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _panel(n: int = 80) -> pd.DataFrame:
    """Two AR(1) series at very different levels, interleaved by date."""
    rng = np.random.default_rng(3)
    rows = []
    for group, level in (("A", 100.0), ("B", 1000.0)):
        y = np.full(n, level)
        noise = rng.normal(scale=5, size=n)
        for t in range(1, n):
            y[t] = level + 0.8 * (y[t - 1] - level) + noise[t]
        for t, day in enumerate(pd.date_range("2018-01-01", periods=n, freq="MS")):
            rows.append(
                {"date": day.strftime("%Y-%m-%d"), "country": group, "x1": rng.normal(), "y": y[t]}
            )
    return pd.DataFrame(rows).sort_values(["date", "country"]).reset_index(drop=True)


def _config(fit_mode: str, group_by=None) -> dict:
    params = {"lags": "1"}
    if group_by is not None:
        params["group_by"] = group_by
    return {
        "column_roles": {"target": "y", "date": "date", "group": "country", "predictors": ["x1"]},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [
            {
                "name": "lagged",
                "formula": "y ~ x1",
                "steps": [{"type": "step_lag", "columns": {"all_of": ["y"]}, "params": params}],
            }
        ],
        "models": [
            {
                "name": "Linear Regression",
                "model_type": "linear_reg",
                "engine": "sklearn",
                "params": {},
            }
        ],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "random_seed": 1},
    }


def _executor(tmp_path, config) -> WorkflowExecutor:
    path = tmp_path / "panel.csv"
    _panel().to_csv(path, index=False)
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


@pytest.mark.parametrize(
    "fit_mode,group_by,expected",
    [
        ("global", None, "country"),
        ("standard", None, "country"),
        ("nested", None, None),
        ("auto", None, None),
        ("global", "x1", "x1"),
    ],
)
def test_recipe_lag_groups_by_panel_column(tmp_path, fit_mode, group_by, expected):
    config = _config(fit_mode, group_by)
    ex = _executor(tmp_path, config)
    exclude = ["country"] if fit_mode in ("nested", "auto") else None
    recipe = ex._create_recipe(config["recipes"][0], exclude_columns=exclude)
    assert recipe.steps[0].group_by == expected


def test_global_run_lags_within_each_country(tmp_path):
    result = _executor(tmp_path, _config("global")).execute()
    assert result["status"] == "completed"
    coefs = {c["variable"]: c["coefficient"] for c in result["coefficients"]}
    # Within-series lag of an AR(1) on a level: close to +1 here, never the
    # cross-country -1 the pooled lag produced.
    assert coefs["y_lag_1"] > 0.5
    test_rmse = [
        s["value"] for s in result["stats"] if s.get("metric") == "rmse" and s["split"] == "test"
    ]
    assert test_rmse and test_rmse[0] < 10


@pytest.fixture(scope="module")
def client():
    from main import app

    return TestClient(app)


def _validate(client, file_id: str, config: dict) -> dict:
    _data_cache[file_id] = _panel()
    payload = dict(config, data_file_id=file_id)
    try:
        response = client.post("/api/workflow/validate", json=payload)
        assert response.status_code == 200, response.text
        return response.json()
    finally:
        _data_cache.pop(file_id, None)


def test_validate_names_the_group_by_on_a_global_run(client):
    body = _validate(client, "c14_global", _config("global"))
    notes = [w for w in body["warnings"] if "step_lag" in w]
    assert len(notes) == 1
    assert "Group By = country" in notes[0]


@pytest.mark.parametrize("fit_mode,group_by", [("nested", None), ("global", "country")])
def test_validate_is_quiet_when_nothing_is_regrouped(client, fit_mode, group_by):
    body = _validate(client, f"c14_{fit_mode}", _config(fit_mode, group_by))
    assert not [w for w in body["warnings"] if "step_lag" in w]
