"""As-of vintage filter runs before every dashboard route that reads rows (R9)."""

from __future__ import annotations

import importlib
import json
import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from py_backtest.vintage_utils import create_vintage_data  # noqa: E402
from services.as_of import apply_as_of, cap_history_at_as_of  # noqa: E402

CUTOFF = "2024-06-30"
AS_OF = {
    "vintage_column": "as_of_date",
    "as_of_date": CUTOFF,
    "selection": "latest",
}


def _vintage() -> pd.DataFrame:
    """Six monthly observations, three vintages each, from create_vintage_data."""
    final = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6, freq="MS"),
            "sales": [10.0, 12.0, 11.0, 13.0, 14.0, 15.0],
            "price": [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],
        }
    )
    frame = create_vintage_data(
        final,
        date_column="date",
        n_revisions=3,
        as_of_col="as_of_date",
        seed=1,
    )
    frame["leak"] = (pd.to_datetime(frame["as_of_date"]) > pd.Timestamp(CUTOFF)).astype(int)
    return frame.reset_index(drop=True)


def _no_later(frame: pd.DataFrame) -> None:
    assert int(frame["leak"].max()) == 0
    assert pd.to_datetime(frame["as_of_date"]).max() <= pd.Timestamp(CUTOFF)


def _seed(tmp_path, monkeypatch):
    from config import settings
    import api.routes.data as data_routes

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    data_routes._data_cache.clear()
    frame = _vintage()
    file_id = str(uuid.uuid4())
    frame.to_csv(tmp_path / "{0}.csv".format(file_id), index=False)
    data_routes._cache_set(file_id, frame)
    return file_id, frame


def test_absent_as_of_returns_the_same_frame():
    raw = _vintage()
    filtered, meta = apply_as_of(raw, None, date_column="date")
    assert meta is None
    assert filtered is raw
    assert int(filtered["leak"].sum()) > 0


def test_latest_keeps_one_row_per_date_and_drops_later_vintages():
    raw = _vintage()
    filtered, meta = apply_as_of(raw, AS_OF, date_column="date")
    _no_later(filtered)
    assert meta["rows_before"] == len(raw) == 18
    assert meta["rows_after"] == 6
    assert filtered["date"].nunique() == 6
    assert meta["as_of_date"] == CUTOFF
    assert meta["selection"] == "latest"


def test_exact_selection_keeps_only_that_vintage():
    raw = _vintage()
    spec = dict(AS_OF)
    spec["as_of_date"] = "2024-01-01"
    spec["selection"] = "exact"
    filtered, meta = apply_as_of(raw, spec, date_column="date")
    assert meta["selection"] == "exact"
    assert set(pd.to_datetime(filtered["as_of_date"]).dt.date.astype(str)) == {"2024-01-01"}


def test_group_by_keeps_one_vintage_per_group_and_date():
    dates = pd.date_range("2024-01-01", periods=6, freq="MS")
    rows = []
    for region in ("North", "South"):
        for index, date in enumerate(dates):
            rows.append(
                {
                    "date": date,
                    "region": region,
                    "sales": 10.0 + index,
                    "price": 1.0 + index,
                }
            )
    raw = create_vintage_data(
        pd.DataFrame(rows),
        date_column="date",
        n_revisions=3,
        as_of_col="as_of_date",
        seed=1,
    )
    filtered, meta = apply_as_of(raw, AS_OF, date_column="date", group_column="region")
    assert meta["rows_before"] == 36
    assert meta["rows_after"] == 12
    assert meta["group_column"] == "region"
    assert pd.to_datetime(filtered["as_of_date"]).max() <= pd.Timestamp(CUTOFF)
    counted = filtered.groupby(["region", "date"]).size()
    assert int(counted.max()) == 1


def test_preview_explore_and_profile_filter_before_they_respond(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    file_id, raw = _seed(tmp_path, monkeypatch)
    client = TestClient(app)
    params = {
        "date_column": "date",
        "vintage_column": "as_of_date",
        "as_of_date": CUTOFF,
        "as_of_selection": "latest",
    }

    plain = client.get("/api/data/preview/{0}".format(file_id))
    assert plain.status_code == 200
    assert plain.json()["rows"] == len(raw)
    assert plain.json().get("as_of") in (None, {})

    preview = client.get("/api/data/preview/{0}".format(file_id), params=params)
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["rows"] == 6
    assert body["as_of"]["rows_before"] == len(raw)
    assert body["as_of"]["rows_after"] == 6
    assert max(row["leak"] for row in body["preview"]) == 0

    explore = client.get("/api/data/explore/{0}".format(file_id), params=params)
    assert explore.status_code == 200, explore.text
    explored = explore.json()
    assert explored["rows"] == 6
    assert max(row["leak"] for row in explored["data"]) == 0

    plain_explore = client.get("/api/data/explore/{0}".format(file_id))
    assert plain_explore.json()["rows"] == len(raw)
    assert "as_of" not in plain_explore.json()

    profile = client.post("/api/data/analyze/{0}".format(file_id), params=params)
    assert profile.status_code == 200, profile.text
    leak = next(col for col in profile.json()["columns"] if col["name"] == "leak")
    assert leak["unique_count"] == 1

    plain_profile = client.post("/api/data/analyze/{0}".format(file_id))
    plain_leak = next(col for col in plain_profile.json()["columns"] if col["name"] == "leak")
    assert plain_leak["unique_count"] == 2


def test_executor_filters_before_the_split_and_drops_the_vintage_predictor(tmp_path, monkeypatch):
    import services.workflow_executor as executor_mod
    from services.workflow_executor import WorkflowExecutor

    frame = _vintage()
    path = tmp_path / "vintage.csv"
    frame.to_csv(path, index=False)
    captured = {}

    def _stop(data, *args, **kwargs):
        captured["n"] = len(data)
        captured["columns"] = list(data.columns)
        captured["leak"] = int(data["leak"].max()) if "leak" in data.columns else None
        raise RuntimeError("stop-after-split")

    monkeypatch.setattr(executor_mod, "initial_time_split", _stop)
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "predictors": ["price", "as_of_date"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "as_of": dict(AS_OF, date_column="date"),
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [{"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False, "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="stop-after-split"):
        ex.execute()

    assert captured["n"] == 6
    assert captured["leak"] == 0
    assert "as_of_date" not in captured["columns"]
    roles = ex.config["column_roles"]
    assert "as_of_date" not in roles["predictors"]
    assert "as_of_date" in roles["exclude"]


def test_executor_without_as_of_keeps_every_revision(tmp_path, monkeypatch):
    import services.workflow_executor as executor_mod
    from services.workflow_executor import WorkflowExecutor

    frame = _vintage()
    path = tmp_path / "vintage.csv"
    frame.to_csv(path, index=False)
    captured = {}

    def _stop(data, *args, **kwargs):
        captured["n"] = len(data)
        captured["leak"] = int(data["leak"].max())
        raise RuntimeError("stop-after-split")

    monkeypatch.setattr(executor_mod, "initial_time_split", _stop)
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "predictors": ["price"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [{"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="stop-after-split"):
        ex.execute()
    assert captured["n"] == len(frame)
    assert captured["leak"] == 1


def test_bake_counts_the_filtered_rows(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    file_id, raw = _seed(tmp_path, monkeypatch)
    client = TestClient(app)
    baked = client.post(
        "/api/recipes/bake",
        json={
            "file_id": file_id,
            "formula": "sales ~ price",
            "steps": [],
            "as_of": AS_OF,
            "date_column": "date",
        },
    )
    assert baked.status_code == 200, baked.text
    body = baked.json()
    assert body.get("error") in (None, "")
    assert body["row_count_before"] == 6

    plain = client.post(
        "/api/recipes/bake",
        json={"file_id": file_id, "formula": "sales ~ price", "steps": []},
    )
    assert plain.status_code == 200, plain.text
    assert plain.json()["row_count_before"] == len(raw)


def test_recommend_sees_the_filtered_frame(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import py_mcp.recommend_engine as engine

    file_id, raw = _seed(tmp_path, monkeypatch)
    captured = {}
    real = engine.analyze_columns

    def _spy(df, *args, **kwargs):
        captured["n"] = len(df)
        captured["leak"] = int(df["leak"].max())
        return real(df, *args, **kwargs)

    monkeypatch.setattr(engine, "analyze_columns", _spy)
    client = TestClient(app)
    response = client.post(
        "/api/recipes/recommend",
        json={
            "dataset_id": file_id,
            "outcome": "sales",
            "as_of": AS_OF,
            "date_column": "date",
        },
    )
    assert response.status_code == 200, response.text
    assert captured["n"] == 6
    assert captured["leak"] == 0

    captured.clear()
    plain = client.post(
        "/api/recipes/recommend",
        json={"dataset_id": file_id, "outcome": "sales"},
    )
    assert plain.status_code == 200, plain.text
    assert captured["n"] == len(raw)
    assert captured["leak"] == 1


def test_formula_validate_drops_the_vintage_column_from_dot_predictors(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    file_id, _raw = _seed(tmp_path, monkeypatch)
    client = TestClient(app)
    filtered = client.post(
        "/api/formula/validate",
        json={
            "formula": "sales ~ .",
            "data_file_id": file_id,
            "as_of": AS_OF,
            "date_column": "date",
        },
    )
    assert filtered.status_code == 200, filtered.text
    names = filtered.json()["resolved_predictors"]
    assert "as_of_date" not in names
    assert "price" in names

    plain = client.post(
        "/api/formula/validate",
        json={"formula": "sales ~ .", "data_file_id": file_id},
    )
    assert "as_of_date" in plain.json()["resolved_predictors"]


def test_automl_build_receives_the_filtered_frame(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import api.routes.automl as automl_routes

    file_id, raw = _seed(tmp_path, monkeypatch)
    captured = {}

    def _stub(data, outcome, preset, date_column, group_column):
        captured["n"] = len(data)
        captured["leak"] = int(data["leak"].max())
        return {
            "leaderboard": [],
            "data_info": {"rows": len(data)},
            "preset": preset,
            "n_workflows": 0,
            "outputs_rows": [],
            "metric_name": "rmse",
        }

    monkeypatch.setattr(automl_routes, "_run_automl", _stub)
    monkeypatch.setattr(automl_routes, "_save_automl_results", lambda *args, **kwargs: None)
    client = TestClient(app)
    response = client.post(
        "/api/automl/build",
        json={
            "file_id": file_id,
            "preset": "quick",
            "outcome": "sales",
            "date_column": "date",
            "as_of": AS_OF,
        },
    )
    assert response.status_code == 200, response.text
    assert captured["n"] == 6
    assert captured["leak"] == 0

    captured.clear()
    plain = client.post(
        "/api/automl/build",
        json={"file_id": file_id, "preset": "quick", "outcome": "sales", "date_column": "date"},
    )
    assert plain.status_code == 200, plain.text
    assert captured["n"] == len(raw)
    assert captured["leak"] == 1


def test_backtest_vintage_cv_and_run_see_the_filtered_frame(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import api.routes.backtest as backtest_routes

    vintage_cv_mod = importlib.import_module("py_backtest.vintage_cv")

    file_id, raw = _seed(tmp_path, monkeypatch)
    captured = {}

    class _Split(object):
        def __init__(self, data):
            self._data = data

        def training(self):
            return self._data.iloc[:1]

        def testing(self):
            return self._data.iloc[:1]

        def get_vintage_info(self):
            return {
                "vintage_date": pd.to_datetime(self._data["as_of_date"]).max(),
                "lead_time": "0",
                "test_window_span": "0",
                "forecast_horizon": "0",
            }

    class _FakeCV(object):
        def __init__(self, data, **kwargs):
            captured["n"] = len(data)
            captured["leak"] = int(data["leak"].max())
            self.splits = [_Split(data)]

    monkeypatch.setattr(vintage_cv_mod, "VintageCV", _FakeCV)
    monkeypatch.setattr(backtest_routes, "_run_backtest_sync", lambda **kwargs: None)
    monkeypatch.setattr(backtest_routes, "_persist_vintage_data", lambda *args, **kwargs: None)
    monkeypatch.setattr(backtest_routes, "_persist_backtest", lambda *args, **kwargs: None)

    client = TestClient(app)
    cv_body = {
        "vintage_col": "as_of_date",
        "date_col": "date",
        "initial": "2 months",
        "assess": "1 month",
        "vintage_selection": "latest",
    }
    created = client.post(
        "/api/backtest/vintage-cv",
        params={"data_file_id": file_id, "as_of_date": CUTOFF},
        json=cv_body,
    )
    assert created.status_code == 200, created.text
    assert captured["n"] == 6
    assert captured["leak"] == 0

    captured.clear()
    plain = client.post(
        "/api/backtest/vintage-cv",
        params={"data_file_id": file_id},
        json=cv_body,
    )
    assert plain.status_code == 200, plain.text
    assert captured["n"] == len(raw)
    assert captured["leak"] == 1

    captured.clear()
    ran = client.post(
        "/api/backtest/run",
        json={
            "data_file_id": file_id,
            "workflow_config": {"model_type": "linear_reg"},
            "vintage_cv": cv_body,
            "as_of": AS_OF,
        },
    )
    assert ran.status_code == 200, ran.text
    # A backtest run builds its folds from every vintage published by the
    # as-of date (each fold then picks its own vintage), so it sees more than
    # the one-row-per-date snapshot, and still nothing published later.
    assert captured["n"] == int((raw["leak"] == 0).sum())
    assert captured["n"] > 6
    assert captured["leak"] == 0


def test_forecast_origin_is_the_as_of_date_and_later_history_is_dropped(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app

    _seed(tmp_path, monkeypatch)
    job_id = str(uuid.uuid4())
    payload = {
        "metadata": {"as_of": dict(AS_OF)},
        "outputs": [
            {"date": "2024-05-01", "actual": 1.0, "split": "train", ".pred": 1.0},
            {"date": "2024-08-01", "actual": 9.0, "split": "train", ".pred": 9.0},
            {"date": "2024-09-01", "split": "forecast", ".pred": 3.0},
        ],
    }
    (tmp_path / "{0}.json".format(job_id)).write_text(json.dumps(payload))
    client = TestClient(app)
    response = client.post(
        "/api/forecast/generate",
        json={"workflow_id": job_id, "horizon": 1, "frequency": "MS"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["origin"] == CUTOFF
    assert body["predictions"] == [3.0]
    assert "2024-08-01" not in (body.get("historical_dates") or [])
    assert "2024-05-01" in (body.get("historical_dates") or [])

    plain_id = str(uuid.uuid4())
    plain_payload = dict(payload)
    plain_payload["metadata"] = {}
    (tmp_path / "{0}.json".format(plain_id)).write_text(json.dumps(plain_payload))
    plain = client.post(
        "/api/forecast/generate",
        json={"workflow_id": plain_id, "horizon": 1, "frequency": "MS"},
    )
    assert plain.status_code == 200, plain.text
    assert plain.json()["origin"] is None
    assert "2024-08-01" in (plain.json().get("historical_dates") or [])


def test_cap_history_without_as_of_keeps_every_point():
    dates, values, origin = cap_history_at_as_of(["2024-05-01", "2024-08-01"], [1.0, 9.0], None)
    assert origin is None
    assert dates == ["2024-05-01", "2024-08-01"]
    assert values == [1.0, 9.0]


def test_results_metadata_returns_the_stored_as_of(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import api.routes.results as results_routes

    _seed(tmp_path, monkeypatch)
    results_routes._results_cache.clear()
    job_id = str(uuid.uuid4())
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [],
        "metadata": {"as_of": dict(AS_OF)},
    }
    (tmp_path / "{0}.json".format(job_id)).write_text(json.dumps(payload))
    client = TestClient(app)
    response = client.get("/api/results/{0}/metadata".format(job_id))
    assert response.status_code == 200, response.text
    assert response.json()["metadata"]["as_of"]["as_of_date"] == CUTOFF
    assert response.json()["metadata"]["as_of"]["vintage_column"] == "as_of_date"


def test_whatif_predict_and_features_drop_later_vintages(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import api.routes.whatif as whatif_routes

    _seed(tmp_path, monkeypatch)
    frame = _vintage()

    class _Fit(object):
        formula = "sales ~ price"
        _raw_training_data = frame

    monkeypatch.setattr(
        whatif_routes,
        "_load_fitted_workflows",
        lambda workflow_id: {"model": _Fit()},
    )
    captured = {}

    def _capture(features, feature_cols, training_data):
        captured["n"] = len(training_data)
        captured["leak"] = int(training_data["leak"].max())
        raise HTTPException(status_code=400, detail="stop")

    monkeypatch.setattr(whatif_routes, "_build_prediction_dataframe", _capture)
    client = TestClient(app, raise_server_exceptions=False)
    job_id = str(uuid.uuid4())
    stopped = client.post(
        "/api/whatif/predict",
        json={
            "workflow_id": job_id,
            "features": {"price": 1.2},
            "as_of": AS_OF,
            "date_column": "date",
        },
    )
    assert stopped.status_code == 400
    assert captured["n"] == 6
    assert captured["leak"] == 0

    captured.clear()
    plain = client.post(
        "/api/whatif/predict",
        json={"workflow_id": job_id, "features": {"price": 1.2}},
    )
    assert captured["n"] == len(frame)
    assert captured["leak"] == 1
    assert plain.status_code == 400

    features = client.get(
        "/api/whatif/features/{0}".format(job_id),
        params={
            "date_column": "date",
            "vintage_column": "as_of_date",
            "as_of_date": CUTOFF,
        },
    )
    assert features.status_code == 200, features.text
    leak = next(item for item in features.json()["features"] if item["name"] == "leak")
    assert leak["max"] == 0

    plain_features = client.get("/api/whatif/features/{0}".format(job_id))
    plain_leak = next(item for item in plain_features.json()["features"] if item["name"] == "leak")
    assert plain_leak["max"] == 1


def test_whatif_sensitivity_uses_the_filtered_training_rows(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    import api.routes.whatif as whatif_routes

    frame = _vintage()

    class _Fit(object):
        formula = "sales ~ price"
        _raw_training_data = frame

        def predict(self, data):
            raise RuntimeError("stop")

    monkeypatch.setattr(
        whatif_routes,
        "_load_fitted_workflows",
        lambda workflow_id: {"model": _Fit()},
    )
    captured = {}
    real_cap = whatif_routes._cap_training_as_of

    def _spy(training_data, as_of, date_column, group_column):
        filtered = real_cap(training_data, as_of, date_column, group_column)
        captured["leak"] = int(filtered["leak"].max())
        captured["n"] = len(filtered)
        return filtered

    monkeypatch.setattr(whatif_routes, "_cap_training_as_of", _spy)
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/api/whatif/sensitivity",
        json={
            "workflow_id": str(uuid.uuid4()),
            "vary_feature": "leak",
            "as_of": AS_OF,
            "date_column": "date",
            "n_points": 2,
        },
    )
    assert response.status_code == 500
    assert captured["n"] == 6
    assert captured["leak"] == 0
    assert "stop" in response.text
