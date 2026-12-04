"""Date-window filter is applied before the train/test split (R3)."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from py_rsample import initial_time_split  # noqa: E402
from services.date_window import apply_date_window  # noqa: E402


def _staggered_panel() -> pd.DataFrame:
    """Group A starts in January; group B starts in June. Both end in December."""
    rows = []
    for month in range(1, 13):
        rows.append(
            {
                "date": "2020-{0:02d}-01".format(month),
                "region": "A",
                "sales": month,
                "price": 1.0 + month / 10.0,
            }
        )
    for month in range(6, 13):
        rows.append(
            {
                "date": "2020-{0:02d}-01".format(month),
                "region": "B",
                "sales": 100 + month,
                "price": 2.0 + month / 10.0,
            }
        )
    return pd.DataFrame(rows)


def _bounds(frame: pd.DataFrame):
    # initial_time_split requires a globally ascending date column. The window
    # preserves row order; sort here the same way a caller must before the split.
    ordered = frame.sort_values("date").reset_index(drop=True)
    split = initial_time_split(ordered, prop=0.8, date_column="date")
    train_min = pd.to_datetime(split.analysis()["date"]).min()
    test_min = pd.to_datetime(split.assessment()["date"]).min()
    test_max = pd.to_datetime(split.assessment()["date"]).max()
    return train_min, test_min, test_max


def test_absent_window_leaves_the_split_unchanged():
    raw = _staggered_panel()
    filtered, stats = apply_date_window(raw, date_column="date", group_column="region")
    assert stats["applied"] is False
    assert stats["rows_before"] == stats["rows_after"] == len(raw)
    assert filtered is raw
    train_min, _, _ = _bounds(filtered)
    assert train_min == pd.Timestamp("2020-01-01")


def test_trim_to_common_start_moves_train_and_test_boundaries():
    raw = _staggered_panel()
    filtered, stats = apply_date_window(
        raw,
        date_column="date",
        group_column="region",
        trim_to_common_start=True,
    )
    assert stats["rows_before"] == 19
    assert stats["rows_after"] == 14
    assert stats["groups_before"] == 2
    assert stats["groups_after"] == 2
    assert stats["common_start"] == "2020-06-01"
    train_min, test_min, test_max = _bounds(filtered)
    assert train_min >= pd.Timestamp("2020-06-01")
    assert test_min >= pd.Timestamp("2020-06-01")
    assert test_max == pd.Timestamp("2020-12-01")
    raw_train, _, _ = _bounds(raw)
    assert raw_train < pd.Timestamp("2020-06-01")


def test_explicit_range_moves_train_and_test_inside_the_window():
    raw = _staggered_panel()
    filtered, stats = apply_date_window(
        raw,
        date_column="date",
        group_column="region",
        start="2020-07-01",
        end="2020-09-01",
    )
    assert stats["applied"] is True
    assert stats["rows_before"] == 19
    assert stats["rows_after"] == 6  # Jul/Aug/Sep × 2 groups
    assert stats["groups_after"] == 2
    train_min, test_min, test_max = _bounds(filtered)
    assert train_min >= pd.Timestamp("2020-07-01")
    assert test_min >= pd.Timestamp("2020-07-01")
    assert test_max <= pd.Timestamp("2020-09-01")


def test_range_is_applied_before_the_common_start():
    raw = _staggered_panel()
    filtered, stats = apply_date_window(
        raw,
        date_column="date",
        group_column="region",
        start="2020-08-01",
        end="2020-10-01",
        trim_to_common_start=True,
    )
    assert stats["common_start"] == "2020-08-01"
    assert pd.to_datetime(filtered["date"]).min() == pd.Timestamp("2020-08-01")
    assert pd.to_datetime(filtered["date"]).max() == pd.Timestamp("2020-10-01")


def test_window_that_removes_every_row_raises():
    with pytest.raises(ValueError, match="every row"):
        apply_date_window(
            _staggered_panel(),
            date_column="date",
            start="2021-01-01",
            end="2021-02-01",
        )


def test_executor_hands_the_windowed_frame_to_the_split(tmp_path, monkeypatch):
    import services.workflow_executor as executor_mod
    from services.workflow_executor import WorkflowExecutor

    frame = _staggered_panel()
    path = tmp_path / "panel.csv"
    frame.to_csv(path, index=False)
    captured = {}

    def _stop(data, *args, **kwargs):
        captured["n"] = len(data)
        captured["min"] = pd.to_datetime(data["date"]).min()
        raise RuntimeError("stop-after-split")

    monkeypatch.setattr(executor_mod, "initial_time_split", _stop)
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "group": "region",
            "predictors": ["price"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "date_window": {
            "date_column": "date",
            "group_column": "region",
            "trim_to_common_start": True,
        },
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="stop-after-split"):
        ex.execute()

    assert captured["n"] == 14
    assert captured["min"] >= pd.Timestamp("2020-06-01")


def test_executor_without_a_window_still_splits_the_full_series(tmp_path, monkeypatch):
    import services.workflow_executor as executor_mod
    from services.workflow_executor import WorkflowExecutor

    path = tmp_path / "panel.csv"
    _staggered_panel().to_csv(path, index=False)
    captured = {}

    def _stop(data, *args, **kwargs):
        captured["n"] = len(data)
        captured["min"] = pd.to_datetime(data["date"]).min()
        raise RuntimeError("stop-after-split")

    monkeypatch.setattr(executor_mod, "initial_time_split", _stop)
    config = {
        "column_roles": {
            "target": "sales",
            "date": "date",
            "group": "region",
            "predictors": ["price"],
        },
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "formula", "formula": "sales ~ price", "steps": []}],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse"]},
        "execution": {"n_jobs": 1, "generate_shap": False},
    }
    ex = WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="stop-after-split"):
        ex.execute()
    assert captured["n"] == 19
    assert captured["min"] == pd.Timestamp("2020-01-01")


def test_preview_route_reports_before_and_after(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from config import settings
    import api.routes.data as data_routes
    from main import app

    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    data_routes._data_cache.clear()
    file_id = str(uuid.uuid4())
    frame = _staggered_panel()
    frame.to_csv(tmp_path / "{0}.csv".format(file_id), index=False)
    data_routes._cache_set(file_id, frame)

    client = TestClient(app)
    plain = client.get("/api/data/preview/{0}".format(file_id))
    assert plain.status_code == 200
    body = plain.json()
    assert body["rows"] == 19
    assert body.get("date_window") in (None, {})

    windowed = client.get(
        "/api/data/preview/{0}".format(file_id),
        params={
            "date_column": "date",
            "group_column": "region",
            "trim_to_common_start": "true",
            "rows": 100,
        },
    )
    assert windowed.status_code == 200, windowed.text
    payload = windowed.json()
    assert payload["rows"] == 14
    assert payload["date_window"]["rows_before"] == 19
    assert payload["date_window"]["rows_after"] == 14
    assert payload["date_window"]["groups_before"] == 2
    assert payload["date_window"]["groups_after"] == 2
    assert payload["date_window"]["common_start"] == "2020-06-01"
    preview_dates = [row["date"][:10] for row in payload["preview"]]
    assert min(preview_dates) >= "2020-06-01"
