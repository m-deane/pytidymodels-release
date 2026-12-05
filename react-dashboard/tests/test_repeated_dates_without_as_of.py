"""A run on revised data with no as-of snapshot says that it fits every revision.

Loading ``example-gdist_fvm_vintage`` and leaving the As-of card empty fitted
three rows per observation date with no word from ``/api/workflow/validate`` or
the run. Both now carry a warning naming the column the repeats differ by.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes.data import _data_cache  # noqa: E402
from py_backtest.vintage_utils import create_vintage_data  # noqa: E402
from services.as_of import repeated_dates_without_as_of  # noqa: E402

AS_OF = {"vintage_column": "as_of_date", "as_of_date": "2024-06-30", "selection": "latest"}


def _vintage() -> pd.DataFrame:
    final = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
            "sales": [10.0, 12.0, 11.0, 13.0, 14.0, 15.0],
            "price": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        }
    )
    frame = create_vintage_data(
        final, date_column="date", n_revisions=3, as_of_col="as_of_date", seed=1
    )
    return frame.reset_index(drop=True)


def _config(as_of=None) -> dict:
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "predictors": ["price"],
            "exclude": ["as_of_date"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [{"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False, "type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 42},
    }
    if as_of:
        config["as_of"] = dict(as_of, date_column="date")
    return config


def test_helper_names_the_column_the_repeats_differ_by():
    message = repeated_dates_without_as_of(_vintage(), "date", None, ["as_of_date"])
    assert message is not None
    assert "6 observation dates appear on more than one row (18 rows)" in message
    assert "'as_of_date'" in message
    assert "as-of date" in message


def test_helper_is_silent_on_one_row_per_date_and_within_groups():
    frame = _vintage()
    latest = frame.sort_values("as_of_date").drop_duplicates("date", keep="last")
    assert repeated_dates_without_as_of(latest, "date", None, ["as_of_date"]) is None
    panel = pd.concat([latest.assign(g="a"), latest.assign(g="b")])
    assert repeated_dates_without_as_of(panel, "date", "g") is None
    assert "within the same group" in repeated_dates_without_as_of(
        pd.concat([panel, panel]), "date", "g"
    )
    assert repeated_dates_without_as_of(frame, None, None) is None


def _run_until_split(tmp_path, monkeypatch, config):
    import services.workflow_executor as executor_mod
    from services.workflow_executor import WorkflowExecutor

    path = tmp_path / "vintage.csv"
    _vintage().to_csv(path, index=False)

    def _stop(*args, **kwargs):
        raise RuntimeError("stop-after-split")

    monkeypatch.setattr(executor_mod, "initial_time_split", _stop)
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="stop-after-split"):
        ex.execute()
    return ex


def test_run_without_as_of_warns(tmp_path, monkeypatch):
    ex = _run_until_split(tmp_path, monkeypatch, _config())
    assert any("no as-of snapshot is set" in w for w in ex._run_warnings), ex._run_warnings


def test_run_with_as_of_does_not_warn(tmp_path, monkeypatch):
    ex = _run_until_split(tmp_path, monkeypatch, _config(AS_OF))
    assert not [w for w in ex._run_warnings if "as-of snapshot" in w], ex._run_warnings


@pytest.fixture(scope="module")
def client():
    from main import app

    return TestClient(app)


def _validate(client, config: dict) -> dict:
    file_id = "repeated_dates_no_as_of"
    _data_cache[file_id] = _vintage()
    try:
        response = client.post("/api/workflow/validate", json=dict(config, data_file_id=file_id))
        assert response.status_code == 200, response.text
        return response.json()
    finally:
        _data_cache.pop(file_id, None)


def test_validate_warns_without_as_of(client):
    body = _validate(client, _config())
    assert any("no as-of snapshot is set" in w for w in body["warnings"]), body


def test_validate_is_quiet_with_as_of(client):
    body = _validate(client, _config(AS_OF))
    assert not [w for w in body["warnings"] if "as-of snapshot" in w], body
