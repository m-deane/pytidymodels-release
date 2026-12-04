"""Numeric columns whose name contains "date" or "time" stay numeric on load.

Before the fix the loaders passed every such column to ``pd.to_datetime``,
which reads numbers as nanoseconds since 1970: ``lead_time``,
``candidate_score`` and ``update_rate`` became 1970 timestamps and dropped out
of correlations and feature selection without a warning. Real upload,
feature-selection and executor code, no mocks.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from api.routes import feature_selection as fs_route  # noqa: E402
from config import settings  # noqa: E402
from services.csv_dates import parse_date_like_columns  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

NUMERIC = ["lead_time", "candidate_score", "update_rate", "x1"]


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 200
    frame = pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "lead_time": rng.integers(1, 40, size=n),
            "candidate_score": rng.normal(size=n),
            "update_rate": rng.uniform(size=n),
            "x1": rng.normal(size=n),
        }
    )
    frame["y"] = 5 * frame["lead_time"] + 3 * frame["candidate_score"] + rng.normal(size=n)
    return frame


@pytest.fixture
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    before = set(data_routes._data_cache)
    app = FastAPI()
    app.include_router(data_routes.router, prefix="/api/data")
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _upload(client) -> dict:
    buf = io.StringIO()
    _frame().to_csv(buf, index=False)
    response = client.post(
        "/api/data/upload", files={"file": ("orders.csv", buf.getvalue().encode(), "text/csv")}
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_helper_converts_text_dates_and_leaves_numbers():
    frame = parse_date_like_columns(_frame())
    assert pd.api.types.is_datetime64_any_dtype(frame["order_date"])
    for col in NUMERIC:
        assert pd.api.types.is_numeric_dtype(frame[col]), col
    assert frame["lead_time"].between(1, 39).all()


def test_helper_leaves_unparseable_text_alone():
    frame = pd.DataFrame({"sentiment": ["good", "bad"], "runtime_label": ["a", "b"]})
    out = parse_date_like_columns(frame.copy())
    pd.testing.assert_frame_equal(out, frame)


@pytest.mark.parametrize("drop_cache", [False, True], ids=["cached", "reloaded_from_disk"])
def test_upload_keeps_numeric_columns_and_their_roles(client, drop_cache):
    body = _upload(client)
    columns = {c["name"]: c for c in body["columns"]}
    assert "datetime" in columns["order_date"]["dtype"]
    assert columns["order_date"]["suggested_role"] == "date"
    for col in NUMERIC[:3]:
        assert "datetime" not in columns[col]["dtype"], columns[col]
        assert columns[col]["suggested_role"] != "date", columns[col]

    if drop_cache:
        data_routes._data_cache.pop(body["file_id"], None)
    frame = data_routes._get_data(body["file_id"])
    for col in NUMERIC:
        assert pd.api.types.is_numeric_dtype(frame[col]), col
    assert pd.api.types.is_datetime64_any_dtype(frame["order_date"])


def test_feature_selection_offers_and_keeps_the_real_drivers(client):
    file_id = _upload(client)["file_id"]
    data_routes._data_cache.pop(file_id, None)
    response = client.post(
        "/api/feature-selection/run",
        json={
            "file_id": file_id,
            "outcome": "y",
            "date_column": "order_date",
            "methods": [{"step": "step_select_lasso", "params": {}}],
            "n_jobs": 1,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["candidate_columns"]) == set(NUMERIC)
    result = body["results"][0]
    assert result["status"] == "ok", result
    assert {"lead_time", "candidate_score"} <= set(result["kept"])


def test_executor_load_matches_the_route_loader(tmp_path):
    path = tmp_path / "orders.csv"
    _frame().to_csv(path, index=False)
    executor = WorkflowExecutor(
        data_path=str(path),
        config={"column_roles": {"target": "y", "date": "order_date"}},
        results_dir=tmp_path,
    )
    frame = executor._load_data()
    assert pd.api.types.is_datetime64_any_dtype(frame["order_date"])
    for col in NUMERIC:
        assert pd.api.types.is_numeric_dtype(frame[col]), col
