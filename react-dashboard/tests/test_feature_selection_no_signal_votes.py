"""Feature Selection: methods that learned nothing about a column cast no vote for it.

Real ``py_recipes`` steps on synthetic frames (2026-12 real-use audit, cluster C9).

* A Lasso fit that zeroes every coefficient selected nothing: it keeps every
  candidate with a "keeping all" warning, so the page flags it
  ``kept_all_fallback`` and it casts no consensus vote (it used to vote for
  every column, because SelectFromModel's "mean" of all-zero |coef| is 0).
* A score of exactly zero for every column (importance or coefficient) is the
  same non-selection, whatever the step's warnings say.
* A column with a single value in the rows a method sees is not offered to it:
  pooled when constant over the file, per group when constant in that group.
  It counts as not kept, so filters that keep everything (zv, vif, corr) can
  no longer carry it into the consensus, and Apply never offers it.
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
from services import feature_selection_service as svc  # noqa: E402

FILE_ID = "fs_no_signal_fixture"
NOISE_ID = "fs_no_signal_noise"
FLAT_ID = "fs_no_signal_flat_group"
OUTCOME = "y"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    region = np.where(np.arange(n) % 2 == 0, "North", "South")
    return pd.DataFrame(
        {
            "region": region,
            "x1": x1,
            "x2": x2,
            "x3": rng.normal(size=n),
            # One value over the whole file.
            "flat": 5.0,
            # One value in each region, a different one per region: varies pooled.
            "level": np.where(region == "North", 100.0, 250.0),
            OUTCOME: 2.0 * x1 - 1.0 * x2 + rng.normal(0.0, 0.5, size=n),
        }
    )


def _noise() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 120
    frame = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    frame[OUTCOME] = rng.normal(size=n)
    return frame


def _flat_group() -> pd.DataFrame:
    frame = _frame()
    # Every candidate has a single value in the South rows.
    south = frame["region"] == "South"
    for column in ("x1", "x2", "x3", "flat", "level"):
        frame.loc[south, column] = 1.0
    return frame


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    previous = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = tmp_path_factory.mktemp("uploads")
    data_routes._data_cache[FILE_ID] = _frame()
    data_routes._data_cache[NOISE_ID] = _noise()
    data_routes._data_cache[FLAT_ID] = _flat_group()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        for key in (FILE_ID, NOISE_ID, FLAT_ID):
            data_routes._data_cache.pop(key, None)
        settings.UPLOAD_DIR = previous


def _ok(client, methods, file_id=FILE_ID, **extra):
    body = {"file_id": file_id, "outcome": OUTCOME, "methods": methods}
    body.update(extra)
    response = client.post("/api/feature-selection/run", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_an_all_zero_lasso_is_a_fallback_and_casts_no_vote(client):
    payload = _ok(
        client,
        [
            {"step": "step_select_lasso", "params": {"alpha": 1e6}},
            {"step": "step_pvalue", "params": {}},
        ],
        file_id=NOISE_ID,
    )
    lasso, pvalue = payload["results"]
    assert lasso["status"] == "ok", lasso["error"]
    assert lasso["kept"] == payload["candidate_columns"]
    assert set(lasso["scores"].values()) == {0.0}
    assert lasso["kept_all_fallback"] is True
    assert lasso["warnings"][0] == svc._KEPT_ALL_NOTE
    for row in payload["consensus"]:
        assert "step_select_lasso" not in row["kept_by"]
        assert row["n_methods"] == (0 if pvalue["kept_all_fallback"] else 1)


def test_a_lasso_that_selects_still_votes(client):
    payload = _ok(client, [{"step": "step_select_lasso", "params": {"alpha": 0.1}}])
    (lasso,) = payload["results"]
    assert lasso["kept_all_fallback"] is False
    assert {"x1", "x2"} <= set(lasso["kept"])
    x1 = next(row for row in payload["consensus"] if row["column"] == "x1")
    assert x1["kept_by"] == ["step_select_lasso"]


def test_all_zero_importance_is_flagged_whatever_the_warnings():
    selectable = ["a", "b"]
    assert svc._kept_all_fallback(None, selectable, selectable, [], {"a": 0.0, "b": 0.0}, "higher")
    assert svc._kept_all_fallback(
        None, selectable, selectable, [], {"a": 0.0, "b": -0.0}, "magnitude"
    )
    # One non-zero score is a ranking; p-values of 0 are significant, not empty.
    assert not svc._kept_all_fallback(
        None, selectable, selectable, [], {"a": 0.0, "b": 0.3}, "higher"
    )
    assert not svc._kept_all_fallback(
        None, selectable, selectable, [], {"a": 0.0, "b": 0.0}, "lower"
    )
    # A step that dropped a column made a selection.
    assert not svc._kept_all_fallback(None, selectable, ["a"], [], {"a": 0.0, "b": 0.0}, "higher")


STARTER = [
    {"step": "step_zv", "params": {}},
    {"step": "step_vif", "params": {}},
    {"step": "step_select_corr", "params": {}},
    {"step": "step_select_lasso", "params": {}},
    {"step": "step_filter_rf_importance", "params": {}},
]


def test_a_column_constant_over_the_file_is_not_offered_pooled(client):
    payload = _ok(client, STARTER)
    assert "flat" in payload["candidate_columns"]
    for result in payload["results"]:
        assert result["status"] == "ok", (result["step"], result["error"])
        assert "flat" not in result["kept"], result["step"]
        assert "flat" not in result["scores"], result["step"]
    flat = next(row for row in payload["consensus"] if row["column"] == "flat")
    assert flat["n_kept"] == 0 and flat["kept_by"] == []
    assert any("a single value in these rows (flat)" in w for w in payload["warnings"]), payload[
        "warnings"
    ]
    # "level" varies over the file, so the pooled run still offers it.
    assert any("level" in r["kept"] + r["dropped"] for r in payload["results"])


def test_a_column_constant_in_each_group_is_not_kept_in_any_group(client):
    payload = _ok(
        client,
        STARTER,
        group_column="region",
        per_group=True,
        min_group_rows=30,
    )
    assert payload["groups_run"] == ["North", "South"]
    for group in payload["groups"]:
        for result in group["results"]:
            assert result["status"] == "ok", (group["group"], result["step"], result["error"])
            assert "level" not in result["kept"], (group["group"], result["step"])
            assert "flat" not in result["kept"], (group["group"], result["step"])
        level = next(row for row in group["consensus"] if row["column"] == "level")
        assert level["n_kept"] == 0
    level = next(row for row in payload["cross_group_consensus"] if row["column"] == "level")
    assert level["n_groups_kept"] == 0 and level["n_groups"] == 2
    note = next(w for w in payload["warnings"] if "single value in a group" in w)
    assert "North (flat, level)" in note and "South (flat, level)" in note


def test_a_group_where_every_candidate_is_constant_is_skipped(client):
    payload = _ok(
        client,
        [{"step": "step_vif", "params": {}}],
        file_id=FLAT_ID,
        group_column="region",
        per_group=True,
        min_group_rows=30,
    )
    assert payload["groups_run"] == ["North"]
    (skipped,) = payload["groups_skipped"]
    assert skipped["group"] == "South"
    assert "every candidate column has a single value" in skipped["reason"]
