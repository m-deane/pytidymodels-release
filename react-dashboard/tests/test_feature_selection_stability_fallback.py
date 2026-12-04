"""A fold that kept every candidate as a fallback is not a stability selection.

``step_pvalue`` with a cutoff nothing passes keeps every candidate and is
flagged ``kept_all_fallback``; it casts no consensus vote because it selected
nothing. The stability table used to count such a fold as one that selected
every column. Real ``py_recipes`` steps run here through the real route.
"""

from __future__ import annotations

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

NOISE_ID = "fs_stability_noise"
LATE_SIGNAL_ID = "fs_stability_late_signal"
PREDICTORS = ["n1", "n2", "n3", "n4", "n5", "n6"]
STRICT = [{"step": "step_pvalue", "params": {"threshold": 1e-9}}]


def _noise() -> pd.DataFrame:
    """240 rows, six predictors and an outcome that are all independent noise."""
    rng = np.random.default_rng(20261203)
    n = 240
    frame = pd.DataFrame({name: rng.normal(size=n) for name in PREDICTORS})
    frame.insert(0, "date", pd.date_range("2022-01-01", periods=n, freq="D"))
    frame["y"] = rng.normal(size=n)
    return frame


def _late_signal() -> pd.DataFrame:
    """The outcome follows ``n1`` only in the last third of the rows.

    With three leave-one-block-out folds, the fold that leaves out the last
    block sees noise only and falls back; the other two see the signal.
    """
    frame = _noise()
    late = frame.index >= 160
    frame.loc[late, "y"] = 4.0 * frame.loc[late, "n1"] + 0.1 * frame.loc[late, "y"]
    return frame


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    previous = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = tmp_path_factory.mktemp("uploads")
    data_routes._data_cache[NOISE_ID] = _noise()
    data_routes._data_cache[LATE_SIGNAL_ID] = _late_signal()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.pop(NOISE_ID, None)
        data_routes._data_cache.pop(LATE_SIGNAL_ID, None)
        settings.UPLOAD_DIR = previous


def _run(client, file_id: str) -> dict:
    response = client.post(
        "/api/feature-selection/run",
        json={
            "file_id": file_id,
            "outcome": "y",
            "date_column": "date",
            "methods": STRICT,
            "stability_folds": 3,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_a_method_that_selected_nothing_has_no_stability_selections(client):
    body = _run(client, NOISE_ID)
    result = body["results"][0]
    assert result["status"] == "ok"
    assert result["kept_all_fallback"] is True
    assert sorted(result["kept"]) == PREDICTORS
    assert {row["n_methods"] for row in body["consensus"]} == {0}

    rows = {row["column"]: row for row in body["stability"]}
    assert sorted(rows) == PREDICTORS
    for column in PREDICTORS:
        # No fold made a selection, so there is no frequency to report.
        assert rows[column]["n_selected"] == 0
        assert rows[column]["n_folds"] == 0
        assert rows[column]["frequency"] is None
    fold_notes = [w for w in result["warnings"] if w.startswith("fold ")]
    assert len(fold_notes) == 3
    assert all("no stability vote" in note for note in fold_notes)


def test_only_the_folds_that_selected_count_towards_the_frequency(client):
    body = _run(client, LATE_SIGNAL_ID)
    result = body["results"][0]
    assert result["status"] == "ok"
    assert result["kept_all_fallback"] is False
    assert result["kept"] == ["n1"]

    rows = {row["column"]: row for row in body["stability"]}
    # Folds 1 and 2 keep the late block and select n1; fold 3 leaves it out,
    # finds nothing and falls back to keeping all six.
    assert rows["n1"]["n_folds"] == 2
    assert rows["n1"]["n_selected"] == 2
    assert rows["n1"]["frequency"] == 1.0
    for column in PREDICTORS[1:]:
        assert rows[column]["n_folds"] == 2
        assert rows[column]["n_selected"] == 0
        assert rows[column]["frequency"] == 0.0
    fold_notes = [w for w in result["warnings"] if w.startswith("fold ")]
    assert len(fold_notes) == 1
    assert fold_notes[0].startswith("fold 3/3 ") and "no stability vote" in fold_notes[0]
