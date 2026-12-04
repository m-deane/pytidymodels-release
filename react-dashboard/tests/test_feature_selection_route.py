"""Feature Selection page route and service tests.

Real py_recipes calls on a seeded synthetic frame. No mocks: every kept/dropped
set is compared against a direct ``Recipe(...).step_x(...).prep().bake()`` call.
"""

from __future__ import annotations

import json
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
from py_recipes import Recipe  # noqa: E402

FILE_ID = "fs_route_fixture"
OUTCOME = "y"
DATE_COL = "date"


def _synthetic_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261027)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    noise = {f"noise_{i}": rng.normal(size=n) for i in range(1, 4)}
    # Near-constant: variance around 1e-8, far below the 1e-6 threshold used below.
    near_const = 5.0 + rng.normal(0.0, 1e-4, size=n)
    # Collinear pair: x4 is almost exactly x1.
    x4 = x1 + rng.normal(0.0, 1e-4, size=n)
    y = 2.0 * x1 - 1.5 * x2 + 0.8 * x3 + rng.normal(0.0, 0.5, size=n)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            **noise,
            "near_const": near_const,
            "x4_collinear": x4,
            DATE_COL: dates,
            OUTCOME: y,
        }
    )
    return frame


@pytest.fixture
def frame() -> pd.DataFrame:
    return _synthetic_frame()


@pytest.fixture
def client(frame, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", upload_dir)
    data_routes._data_cache.clear()
    data_routes._data_cache[FILE_ID] = frame.copy()
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.pop(FILE_ID, None)


def _candidates(frame: pd.DataFrame) -> pd.DataFrame:
    cols = [
        c
        for c in frame.columns
        if c not in (OUTCOME, DATE_COL) and pd.api.types.is_numeric_dtype(frame[c])
    ]
    return frame[cols + [OUTCOME]]


def _direct_kept(frame: pd.DataFrame, build) -> tuple[list[str], list[str]]:
    """Direct py_recipes call on the same candidate frame the service uses."""
    work = _candidates(frame)
    candidate_names = [c for c in work.columns if c != OUTCOME]
    rec = build(Recipe(formula=f"{OUTCOME} ~ .", template=work))
    baked = rec.prep(work).bake(work)
    kept = [c for c in candidate_names if c in baked.columns]
    dropped = [c for c in candidate_names if c not in baked.columns]
    return kept, dropped


def _run(client, methods, **extra):
    body = {"file_id": FILE_ID, "outcome": OUTCOME, "methods": methods}
    body.update(extra)
    return client.post("/api/feature-selection/run", json=body)


def _result(payload, step):
    return next(r for r in payload["results"] if r["step"] == step)


# ---------------------------------------------------------------------------
# /steps
# ---------------------------------------------------------------------------


def test_steps_lists_catalogue_with_params(client):
    response = client.get("/api/feature-selection/steps")
    assert response.status_code == 200, response.text
    rows = response.json()
    assert len(rows) > 0
    by_step = {row["step"]: row for row in rows}

    vt = by_step["step_select_variance_threshold"]
    assert vt["runnable"] is True
    assert vt["not_runnable_reason"] is None
    threshold = next(p for p in vt["params"] if p["name"] == "threshold")
    assert threshold["kind"] == "float"
    assert threshold["default"] == 0.0
    assert threshold["required"] is False
    # Hidden globals must never be exposed as method parameters.
    assert {"self", "outcome", "columns", "group_by"}.isdisjoint(p["name"] for p in vt["params"])

    boruta = by_step["step_boruta"]
    assert boruta["heavy"] is True
    assert boruta["needs_outcome"] is True

    vif = by_step["step_vif"]
    assert vif["heavy"] is False
    assert any(p["name"] == "threshold" for p in vif["params"])


# ---------------------------------------------------------------------------
# /eda
# ---------------------------------------------------------------------------


def test_eda_shapes_and_roles(client, frame):
    response = client.get(f"/api/feature-selection/eda/{FILE_ID}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["rows"] == len(frame)

    columns = {c["name"]: c for c in body["columns"]}
    assert columns[DATE_COL]["role"] == "datetime"
    assert columns["x1"]["role"] == "numeric"
    hist = columns["x1"]["histogram"]
    assert len(hist["counts"]) == 20
    assert len(hist["edges"]) == 21
    assert sum(hist["counts"]) == len(frame)
    assert columns[DATE_COL]["histogram"] is None

    corr = body["correlation"]
    assert DATE_COL not in corr["columns"]
    assert OUTCOME in corr["columns"]
    size = len(corr["columns"])
    assert len(corr["matrix"]) == size
    assert all(len(row) == size for row in corr["matrix"])
    # The collinear pair must show near-perfect correlation.
    i, j = corr["columns"].index("x1"), corr["columns"].index("x4_collinear")
    assert corr["matrix"][i][j] > 0.99

    vif = {row["name"]: row["vif"] for row in body["vif"]}
    assert vif["x1"] is None or vif["x1"] > 10.0


def test_eda_nan_and_inf_become_null(client, frame):
    with_gaps = frame.copy()
    with_gaps.loc[:19, "x2"] = np.nan
    with_gaps.loc[20, "x3"] = np.inf
    data_routes._data_cache[FILE_ID] = with_gaps
    response = client.get(f"/api/feature-selection/eda/{FILE_ID}")
    assert response.status_code == 200, response.text
    # Raw JSON must never contain NaN/Infinity tokens.
    assert "NaN" not in response.text
    assert "Infinity" not in response.text
    columns = {c["name"]: c for c in response.json()["columns"]}
    assert columns["x2"]["n_missing"] == 20
    assert columns["x2"]["pct_missing"] == pytest.approx(100.0 * 20 / len(with_gaps), rel=1e-4)
    assert columns["x3"]["max"] is not None  # inf excluded from stats, not propagated


def test_eda_profiles_every_row_of_a_large_file(client):
    """jodi_crude_production.csv has 13121 rows: all of them are profiled, with no
    row-cap warning, and an old client's max_rows query parameter changes nothing."""
    large = pd.read_csv(BACKEND / "sample_data" / "jodi_crude_production.csv")
    assert len(large) > 5000
    data_routes._data_cache[FILE_ID] = large
    for url in (
        f"/api/feature-selection/eda/{FILE_ID}",
        f"/api/feature-selection/eda/{FILE_ID}?max_rows=100",
    ):
        response = client.get(url)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["rows"] == len(large)
        assert not [w for w in body["warnings"] if "rows" in w and "use the first" in w]
        columns = {c["name"]: c for c in body["columns"]}
        for name in large.select_dtypes("number").columns:
            column = columns[name]
            assert column["n_missing"] == int(large[name].isna().sum())
            if column["histogram"] is not None:
                assert sum(column["histogram"]["counts"]) == int(large[name].notna().sum())


def test_eda_unknown_file_is_404(client):
    response = client.get("/api/feature-selection/eda/does_not_exist")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# /run: equality with direct py_recipes calls
# ---------------------------------------------------------------------------


def test_variance_threshold_matches_direct_call(client, frame):
    kept_direct, dropped_direct = _direct_kept(
        frame, lambda rec: rec.step_select_variance_threshold(threshold=1e-6)
    )
    assert "near_const" in dropped_direct

    response = _run(
        client,
        [{"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}],
    )
    assert response.status_code == 200, response.text
    result = _result(response.json(), "step_select_variance_threshold")
    assert result["status"] == "ok", result
    assert sorted(result["kept"]) == sorted(kept_direct)
    assert sorted(result["dropped"]) == sorted(dropped_direct)
    assert result["code"].startswith("rec.step_select_variance_threshold(")


def test_vif_matches_direct_call(client, frame):
    kept_direct, dropped_direct = _direct_kept(
        frame, lambda rec: rec.step_vif(threshold=5.0, outcome=OUTCOME)
    )
    assert dropped_direct, "the collinear pair should trigger a VIF drop"

    response = _run(client, [{"step": "step_vif", "params": {"threshold": 5.0}}])
    assert response.status_code == 200, response.text
    result = _result(response.json(), "step_vif")
    assert result["status"] == "ok", result
    assert sorted(result["kept"]) == sorted(kept_direct)
    assert sorted(result["dropped"]) == sorted(dropped_direct)


def test_select_corr_matches_direct_call(client, frame):
    kept_direct, dropped_direct = _direct_kept(
        frame, lambda rec: rec.step_select_corr(outcome=OUTCOME, threshold=0.9)
    )
    assert dropped_direct, "the collinear pair should be pruned by corr selection"

    response = _run(
        client,
        [{"step": "step_select_corr", "params": {"threshold": 0.9}}],
    )
    assert response.status_code == 200, response.text
    result = _result(response.json(), "step_select_corr")
    assert result["status"] == "ok", result
    assert sorted(result["kept"]) == sorted(kept_direct)
    assert sorted(result["dropped"]) == sorted(dropped_direct)


def test_extraction_step_says_it_replaced_the_candidates(client, frame):
    work = _candidates(frame)
    rec = Recipe(formula=f"{OUTCOME} ~ .", template=work).step_sir(outcome=OUTCOME)
    baked = rec.prep(work).bake(work)
    derived = [str(c) for c in baked.columns if c not in work.columns]
    assert derived, "step_sir with its defaults adds SIR directions"
    assert not [c for c in work.columns if c != OUTCOME and c in baked.columns]

    response = _run(client, [{"step": "step_sir", "params": {}}])
    assert response.status_code == 200, response.text
    result = _result(response.json(), "step_sir")
    assert result["status"] == "ok", result
    assert result["kept"] == []
    note = next(w for w in result["warnings"] if "derived columns" in w)
    assert "replaced every candidate with {0} derived columns".format(len(derived)) in note
    assert all(name in note for name in derived[:5])


def test_consensus_counts_over_ok_methods(client):
    response = _run(
        client,
        [
            {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}},
            {"step": "step_vif", "params": {"threshold": 5.0}},
            {"step": "step_select_corr", "params": {"threshold": 0.9}},
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    ok = [r for r in payload["results"] if r["status"] == "ok"]
    assert len(ok) == 3
    consensus = {row["column"]: row for row in payload["consensus"]}
    assert set(consensus) == set(payload["candidate_columns"])
    for column, row in consensus.items():
        expected_by = [r["step"] for r in ok if column in r["kept"]]
        assert row["kept_by"] == expected_by
        assert row["n_kept"] == len(expected_by)
        assert row["n_methods"] == len(ok)
    counts = [row["n_kept"] for row in payload["consensus"]]
    assert counts == sorted(counts, reverse=True)
    # The near-constant column is dropped by variance thresholding, so it cannot be kept by all.
    assert consensus["near_const"]["n_kept"] < 3


# ---------------------------------------------------------------------------
# /run: validation and per-method failure
# ---------------------------------------------------------------------------


def test_run_unknown_file_is_404(client):
    response = client.post(
        "/api/feature-selection/run",
        json={
            "file_id": "does_not_exist",
            "outcome": OUTCOME,
            "methods": [{"step": "step_vif", "params": {}}],
        },
    )
    assert response.status_code == 404


def test_run_missing_outcome_is_422(client):
    response = client.post(
        "/api/feature-selection/run",
        json={
            "file_id": FILE_ID,
            "outcome": "not_a_column",
            "methods": [{"step": "step_vif", "params": {}}],
        },
    )
    assert response.status_code == 422
    assert "not_a_column" in response.json()["detail"]


def test_unknown_step_is_skipped_not_422(client):
    response = _run(
        client,
        [
            {"step": "step_does_not_exist", "params": {}},
            {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}},
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    skipped = _result(payload, "step_does_not_exist")
    assert skipped["status"] == "skipped"
    assert skipped["kept"] == [] and skipped["dropped"] == []
    assert _result(payload, "step_select_variance_threshold")["status"] == "ok"
    # Skipped methods do not contribute to consensus.
    assert all(row["n_methods"] == 1 for row in payload["consensus"])


def test_raising_method_is_error_and_others_still_ok(client):
    response = _run(
        client,
        [
            # Required model_type left out: the call inside the child raises TypeError.
            # (An unknown parameter name is now a 422 before any process starts.)
            {"step": "step_select_for_model", "params": {}},
            {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}},
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    statuses = [r["status"] for r in payload["results"]]
    assert statuses == ["error", "ok"]
    error = payload["results"][0]
    assert error["error"]
    assert "model_type" in error["error"]
    assert error["kept"] == [] and error["dropped"] == []
    assert payload["consensus"][0]["n_methods"] == 1


def test_old_timeout_field_does_not_stop_a_slow_method(client):
    # step_select_stability takes several seconds on this fixture. The run has
    # no per-method deadline, and a timeout_seconds field from an old client is
    # ignored, so the method finishes and feeds the consensus.
    response = _run(
        client,
        [{"step": "step_select_stability", "params": {}}],
        timeout_seconds=2,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    result = _result(payload, "step_select_stability")
    assert result["status"] == "ok", result
    assert result["error"] is None
    assert result["kept"], result
    assert payload["consensus"][0]["n_methods"] == 1
    assert sorted(row["column"] for row in payload["consensus"]) == sorted(
        payload["candidate_columns"]
    )


def test_fast_method_not_charged_for_child_startup(client):
    # Child start-up (importing py_recipes, ~8-11s) must not count against the
    # method budget: a trivial method with a 2s timeout still succeeds.
    response = _run(
        client,
        [{"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}],
        timeout_seconds=2,
    )
    assert response.status_code == 200, response.text
    assert _result(response.json(), "step_select_variance_threshold")["status"] == "ok"


def test_param_kind_inference_outermost_container_first(client):
    steps = {row["step"]: row for row in client.get("/api/feature-selection/steps").json()}
    kinds = {p["name"]: p["kind"] for p in steps["step_select_lofo"]["params"]}
    assert kinds["feature_groups"] == "other"  # Optional[Dict[str, List[str]]]
    kinds = {p["name"]: p["kind"] for p in steps["step_select_domain_constraints"]["params"]}
    assert kinds["must_keep"] == "list"  # Optional[List[str]]
    kinds = {p["name"]: p["kind"] for p in steps["step_mrmr"]["params"]}
    assert kinds["n_features"] == "float"  # Union[int, float] accepts fractions


def test_run_response_shape_and_code(client):
    response = _run(
        client, [{"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}]
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    json.dumps(payload)  # round-trips as strict JSON
    assert payload["file_id"] == FILE_ID
    assert payload["n_rows_used"] == 300
    assert DATE_COL not in payload["candidate_columns"]
    assert OUTCOME not in payload["candidate_columns"]
    result = payload["results"][0]
    assert isinstance(result["elapsed_seconds"], float)
    assert "rec.step_select_variance_threshold(" in result["code"]


def test_undated_rows_are_dropped_and_every_other_row_used(client):
    cached = data_routes._data_cache[FILE_ID]
    cached.loc[cached.index[:50], DATE_COL] = pd.NaT
    response = _run(
        client,
        [{"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}],
        date_column=DATE_COL,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    # 300 rows minus the 50 with a missing date; no row cap trims the rest.
    assert payload["n_rows_used"] == 250
    assert any("missing" in w and DATE_COL in w for w in payload["warnings"]), payload["warnings"]
    assert not [w for w in payload["warnings"] if "max_rows" in w or "row cap" in w]


def test_run_returns_429_when_all_slots_busy(client, monkeypatch):
    from services import feature_selection_service as svc

    held = [svc._RUN_SLOTS.acquire(blocking=False) for _ in range(2)]
    try:
        response = _run(client, [{"step": "step_select_variance_threshold", "params": {}}])
        assert response.status_code == 429, response.text
    finally:
        for ok in held:
            if ok:
                svc._RUN_SLOTS.release()


def test_filter_step_returns_scores_table_matching_direct_prep(client, frame):
    """W2-H: the filter steps' scores_ table (rank, selected, combine=) reaches the page."""
    params = {"top_n": 3, "threshold": 0.0, "combine": "or"}
    response = _run(client, [{"step": "step_filter_anova", "params": params}])
    assert response.status_code == 200, response.text
    result = _result(response.json(), "step_filter_anova")
    assert result["status"] == "ok", result
    table = result["score_table"]
    assert table, "filter steps publish a scores_ table"

    work = _candidates(frame)
    rec = Recipe(formula=f"{OUTCOME} ~ .", template=work).step_filter_anova(
        outcome=OUTCOME, **params
    )
    direct = rec.prep(work).prepared_steps[0].scores_
    by_var = {row["variable"]: row for row in table}
    assert set(by_var) == set(direct["variable"])
    for _, row in direct.iterrows():
        got = by_var[row["variable"]]
        assert got["rank"] == int(row["rank"])
        assert got["selected"] is bool(row["selected"])
        assert got["score"] == pytest.approx(float(row["score"]), rel=1e-5)  # 6 significant figures
    assert sorted(r["variable"] for r in table if r["selected"]) == sorted(result["kept"])


def test_non_filter_step_has_no_scores_table(client, frame):
    response = _run(
        client,
        [{"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}}],
    )
    result = _result(response.json(), "step_select_variance_threshold")
    assert result["score_table"] is None


def test_run_skips_a_step_whose_optional_package_is_missing(client):
    import importlib.util

    if importlib.util.find_spec("knockpy") is not None:
        pytest.skip("knockpy is installed here, so step_select_knockoff is runnable")
    response = _run(
        client,
        [
            {"step": "step_select_knockoff", "params": {}},
            {"step": "step_select_variance_threshold", "params": {"threshold": 1e-6}},
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    skipped = _result(payload, "step_select_knockoff")
    assert skipped["status"] == "skipped"
    assert "knockpy" in skipped["error"]
    assert _result(payload, "step_select_variance_threshold")["status"] == "ok"


def test_user_cutoff_is_kept_and_default_cutoff_is_disclosed(client):
    response = _run(
        client,
        [
            {"step": "step_filter_anova", "params": {"top_n": 2}},
            {"step": "step_filter_mutual_info", "params": {"random_state": 0}},
        ],
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    user = _result(payload, "step_filter_anova")
    assert user["status"] == "ok", user
    assert "top_n=2" in user["code"] and "top_p" not in user["code"]
    assert len(user["kept"]) == 2
    assert not [w for w in user["warnings"] if w.startswith("No cutoff set")]

    default = _result(payload, "step_filter_mutual_info")
    assert default["status"] == "ok", default
    assert "top_p=0.5" in default["code"]
    assert default["warnings"][0] == "No cutoff set; applied top_p=0.5."
    assert len(default["kept"]) == len(payload["candidate_columns"]) // 2


def test_stability_folds_are_contiguous_leave_one_block_out(frame):
    from services import feature_selection_service as svc

    folds = svc._fold_frames(frame.reset_index(drop=True), 3)
    assert [len(f) for f in folds] == [200, 200, 200]
    # Fold i leaves out block i of the date-ordered frame.
    assert folds[0][DATE_COL].min() == frame[DATE_COL].iloc[100]
    assert folds[2][DATE_COL].max() == frame[DATE_COL].iloc[199]


def test_stability_folds_beyond_the_row_count_is_422(client, frame):
    from services import feature_selection_service as svc

    data_routes._data_cache[FILE_ID] = frame.head(5).copy()
    with pytest.raises(svc.FeatureSelectionError) as excinfo:
        svc.run_feature_selection(
            file_id=FILE_ID,
            outcome=OUTCOME,
            methods=[{"step": "step_select_variance_threshold", "params": {}}],
            stability_folds=6,
        )
    assert excinfo.value.status_code == 422


def test_route_rejects_out_of_range_stability_folds(client):
    for value in (1, 11):
        response = _run(
            client,
            [{"step": "step_select_variance_threshold", "params": {}}],
            stability_folds=value,
        )
        assert response.status_code == 422, (value, response.text)
