"""A real observation dated 1970-01-01 keeps its date when results are loaded.

The loader nulls dates left by a legacy bug that stored an integer row index as
a date: numbers, and strings that are nanosecond offsets from the epoch
(``1970-01-01T00:00:00.000000007``). It used to null every date starting with
``1970-01-01``, which also removed the date of a real observation on that day.
The first test is a real run on a monthly series that starts in January 1970.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

JOB = "9c2e4a6b-1d3f-4b5a-8e7c-0a1b2c3d4e01"

CONFIG = {
    "column_roles": {"target": "y", "date": "date", "predictors": ["x"]},
    "split_config": {"type": "initial_time_split", "prop": 0.8},
    "recipes": [{"name": "base", "formula": "y ~ x", "steps": []}],
    "models": [
        {"name": "Linear Regression", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
    ],
    "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
    "tuning": {"method": "none"},
    "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
    "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
    "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()


def _outputs(client, job_id: str) -> list:
    response = client.get(f"/api/results/{job_id}")
    assert response.status_code == 200, response.text
    return response.json()["outputs"]


def _store(job_id: str, outputs: list) -> None:
    payload = {"outputs": outputs, "coefficients": [], "stats": []}
    (settings.RESULTS_DIR / f"{job_id}.json").write_text(json.dumps(payload))


def _row(date, model_id="wf1", **extra) -> dict:
    return {
        "date": date,
        "actuals": 1.0,
        "fitted": 1.0,
        "split": "train",
        "model_id": model_id,
        **extra,
    }


def test_a_monthly_run_starting_in_january_1970_keeps_its_first_date(client, tmp_path):
    rng = np.random.default_rng(3)
    dates = pd.date_range("1970-01-01", periods=120, freq="MS")
    x = rng.normal(size=len(dates))
    frame = pd.DataFrame({"date": dates, "x": x, "y": 2.0 * x + rng.normal(0, 0.1, len(dates))})
    data_path = tmp_path / "monthly.csv"
    frame.to_csv(data_path, index=False)
    executor = WorkflowExecutor(
        data_path=str(data_path), config=CONFIG, results_dir=settings.RESULTS_DIR
    )
    saved = executor.save_results(executor.execute(), JOB)

    on_disk = json.loads(Path(saved).read_text())["outputs"]
    assert sum(1 for row in on_disk if str(row["date"]).startswith("1970-01-01")) == 1

    served = _outputs(client, JOB)
    assert len(served) == len(on_disk) == 120
    assert [row["date"] for row in served] == [row["date"] for row in on_disk]
    assert all(row["date"] is not None for row in served)
    assert pd.Timestamp(min(row["date"] for row in served)) == pd.Timestamp("1970-01-01")


def test_hourly_observations_on_1970_01_01_keep_their_dates(client):
    hours = pd.date_range("1970-01-01", periods=48, freq="h")
    _store("hourly", [_row(stamp.isoformat()) for stamp in hours])
    served = [row["date"] for row in _outputs(client, "hourly")]
    assert served == [stamp.isoformat() for stamp in hours]


def test_one_observation_dated_1970_01_01_keeps_its_date(client):
    _store("single", [_row("1970-01-01")])
    assert [row["date"] for row in _outputs(client, "single")] == ["1970-01-01"]


def test_an_integer_index_stored_as_dates_is_still_nulled(client):
    """What the legacy bug wrote: row numbers read as nanoseconds since the epoch."""
    legacy = [pd.Timestamp(i).isoformat() for i in range(6)]
    assert legacy[0] == "1970-01-01T00:00:00" and legacy[1].endswith(".000000001")
    _store("legacy", [_row(stamp) for stamp in legacy])
    assert [row["date"] for row in _outputs(client, "legacy")] == [None] * 6


def test_numeric_dates_are_still_nulled(client):
    _store("numeric", [_row(0), _row(1), _row(250.0)])
    assert [row["date"] for row in _outputs(client, "numeric")] == [None, None, None]


def test_a_legacy_model_is_nulled_without_touching_a_real_series_beside_it(client):
    real = [stamp.isoformat() for stamp in pd.date_range("1970-01-01", periods=4, freq="MS")]
    legacy = [pd.Timestamp(i).isoformat() for i in range(4)]
    rows = [_row(stamp, model_id="real") for stamp in real]
    rows += [_row(stamp, model_id="legacy") for stamp in legacy]
    # The same model fitted per group: only group B carries the legacy index.
    rows += [_row(stamp, model_id="panel", group="A") for stamp in real]
    rows += [_row(stamp, model_id="panel", group="B") for stamp in legacy]
    _store("mixed", rows)

    served = _outputs(client, "mixed")
    by_series = {}
    for row in served:
        by_series.setdefault((row["model_id"], row.get("group")), []).append(row["date"])
    assert by_series[("real", None)] == real
    assert by_series[("legacy", None)] == [None] * 4
    assert by_series[("panel", "A")] == real
    assert by_series[("panel", "B")] == [None] * 4


def test_import_applies_the_same_rule(client):
    hours = [stamp.isoformat() for stamp in pd.date_range("1970-01-01", periods=3, freq="h")]
    payload = {
        "outputs": [_row(stamp, model_id="real") for stamp in hours]
        + [_row("1970-01-01T00:00:00.000000123", model_id="legacy")],
        "coefficients": [],
        "stats": [],
    }
    response = client.post(
        "/api/results/import", json={"job_id": "imported", "result_json": payload}
    )
    assert response.status_code == 200, response.text
    stored = json.loads((settings.RESULTS_DIR / "imported.json").read_text())["outputs"]
    assert [row["date"] for row in stored] == hours + [None]
