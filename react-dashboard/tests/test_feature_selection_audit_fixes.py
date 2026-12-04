"""Feature Selection backend fixes from the 2026-11 page audit.

Real ``py_recipes`` steps on a synthetic frame; every kept column and score
comes from the step's own ``prep()`` / ``bake()``.

* Parameters the page publishes are the ones it accepts: recipe bookkeeping
  (``skip``, ``id``) and Python-object parameters it cannot build are not
  offered and are refused; values outside a parameter's kind or choices are
  refused with a 422 before any process starts, at the top level and nested.
* ``Union[number, str]`` parameters publish their named text values.
* A method that selected nothing and kept every candidate is flagged
  (``kept_all_fallback``) and casts no consensus vote.
* step_select_iv's treatment and instruments are fixed inputs, not selections.
* Random steps are seeded by default, so a rerun keeps the same columns.
* Scores keep 6 significant figures; sandbox warnings are left out.
* An outcome with no values is a 422.
* EDA: VIF leaves out the outcome; the group count is a field, not a warning.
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

FILE_ID = "fs_audit_fixture"
NAN_FILE_ID = "fs_audit_nan_outcome"
FEW_FILE_ID = "fs_audit_few_outcome"
OUTCOME = "y"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(20261121)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "region": np.where(np.arange(n) % 2 == 0, "North", "South"),
            "x1": x1,
            "x2": x2,
            "x3": rng.normal(size=n),
            "x4": rng.normal(size=n),
            "cnt": rng.integers(0, 50, size=n),
            OUTCOME: 2.0 * x1 - 1.0 * x2 + rng.normal(0.0, 0.5, size=n),
        }
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    previous = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = tmp_path_factory.mktemp("uploads")
    frame = _frame()
    data_routes._data_cache[FILE_ID] = frame
    no_outcome = frame.copy()
    no_outcome[OUTCOME] = np.nan
    data_routes._data_cache[NAN_FILE_ID] = no_outcome
    few = frame.copy()
    few.loc[few.index >= 12, OUTCOME] = np.nan
    data_routes._data_cache[FEW_FILE_ID] = few
    app = FastAPI()
    app.include_router(fs_route.router, prefix="/api/feature-selection")
    try:
        yield TestClient(app)
    finally:
        data_routes._data_cache.pop(FILE_ID, None)
        data_routes._data_cache.pop(NAN_FILE_ID, None)
        data_routes._data_cache.pop(FEW_FILE_ID, None)
        settings.UPLOAD_DIR = previous


@pytest.fixture(scope="module")
def steps(client):
    response = client.get("/api/feature-selection/steps")
    assert response.status_code == 200, response.text
    return {row["step"]: row for row in response.json()}


def _param(steps, step, name):
    return next((p for p in steps[step]["params"] if p["name"] == name), None)


def _run(client, methods, file_id=FILE_ID, **extra):
    body = {"file_id": file_id, "outcome": OUTCOME, "methods": methods}
    body.update(extra)
    return client.post("/api/feature-selection/run", json=body)


def _ok(client, methods, **extra):
    response = _run(client, methods, **extra)
    assert response.status_code == 200, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Published parameters
# ---------------------------------------------------------------------------


def test_recipe_bookkeeping_is_not_offered(steps):
    for row in steps.values():
        names = {p["name"] for p in row["params"]}
        assert not names & {"skip", "id"}, row["step"]


def test_python_object_parameters_without_a_builder_are_not_offered(steps):
    for step, name in (
        ("step_select_probe", "estimator"),
        ("step_select_lofo", "estimator"),
        ("step_rfe", "estimator"),
        ("step_select_block_permutation", "estimator"),
        ("step_select_block_permutation", "cv_splitter"),
        ("step_select_fold_aware_importance", "estimator"),
        ("step_select_stability", "estimator"),
        ("step_select_ts_cv", "estimator"),
        ("step_select_for_model", "estimator"),
        ("step_select_grouped", "local_step"),
    ):
        assert _param(steps, step, name) is None, (step, name)
    # The allowlisted object parameters stay.
    assert _param(steps, "step_select_ts_cv", "cv")["options"]
    assert _param(steps, "step_select_permutation", "model")["options"]


def test_number_parameters_publish_the_text_values_they_take(steps):
    boruta = _param(steps, "step_boruta", "n_estimators")
    assert (boruta["kind"], boruta["choices"], boruta["default"]) == ("int", ["auto"], "auto")
    lasso = _param(steps, "step_select_lasso", "threshold")
    assert (lasso["kind"], lasso["choices"]) == ("float", ["mean", "median"])
    block = _param(steps, "step_select_block_permutation", "block_size")
    assert (block["kind"], block["choices"]) == ("int", ["auto"])


def test_for_model_model_type_lists_the_routed_model_types(steps):
    choices = _param(steps, "step_select_for_model", "model_type")["choices"]
    assert {"rand_forest", "linear_reg", "arima_reg", "mlp"} <= set(choices)
    assert "passthrough" not in choices and choices == sorted(choices)


# ---------------------------------------------------------------------------
# Refused parameters (422 before any process starts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, fragment",
    [
        ({"step": "step_pvalue", "params": {"skip": True}}, "'skip' is recipe bookkeeping"),
        ({"step": "step_vif", "params": {"id": "a"}}, "'id' is recipe bookkeeping"),
        ({"step": "step_vif", "params": {"bogus": 1}}, "has no parameter named bogus"),
        ({"step": "step_vif", "params": {"columns": ["x1"]}}, "'columns' is set by the page"),
        (
            {"step": "step_select_stepwise", "params": {"direction": "sideways"}},
            "direction must be one of forward, backward, both",
        ),
        (
            {"step": "step_select_for_model", "params": {"model_type": "rand_forrest"}},
            "model_type must be one of",
        ),
        (
            {"step": "step_select_ridge", "params": {"normalize": "false"}},
            "normalize must be true or false",
        ),
        (
            {"step": "step_select_lofo", "params": {"estimator": {"estimator": "random_forest"}}},
            "'estimator' takes a Python object",
        ),
        (
            {"step": "step_boruta", "params": {"n_estimators": "50"}},
            "n_estimators must be a number or one of auto",
        ),
        (
            {"step": "step_select_lasso", "params": {"threshold": "1.25*mean"}},
            "threshold must be a number or one of mean, median",
        ),
        (
            {"step": "step_filter_rf_importance", "params": {"top_n": 2.5}},
            "top_n must be an integer",
        ),
        (
            {"step": "step_filter_rf_importance", "params": {"random_state": 2**40}},
            "random_state must be between 0 and 4294967295",
        ),
        (
            {
                "step": "step_select_permutation",
                "params": {
                    "model": {"estimator": "random_forest", "params": {"random_state": 2**40}}
                },
            },
            "random_state must be at most",
        ),
        (
            {
                "step": "step_select_two_stage",
                "params": {
                    "second": {"step": "step_select_stepwise", "params": {"direction": "x"}}
                },
            },
            "step_select_two_stage.second.direction must be one of",
        ),
        (
            {
                "step": "step_select_two_stage",
                "params": {"first": {"step": "step_vif", "params": {"skip": True}}},
            },
            "step_select_two_stage.first: 'skip' is recipe bookkeeping",
        ),
    ],
)
def test_a_parameter_the_page_does_not_offer_is_refused(client, method, fragment):
    response = _run(client, [method])
    assert response.status_code == 422, response.text
    assert fragment in response.json()["detail"]


def test_accepted_values_still_run(client):
    payload = _ok(
        client,
        [
            {"step": "step_boruta", "params": {"n_estimators": 30, "max_iter": 10}},
            {"step": "step_boruta", "params": {"n_estimators": "auto", "max_iter": 10}},
            {"step": "step_select_lasso", "params": {"threshold": "median"}},
            # An integral float for an int parameter is the same number.
            {"step": "step_filter_rf_importance", "params": {"top_n": 2.0}},
            {"step": "step_select_for_model", "params": {"model_type": "rand_forest", "top_n": 2}},
        ],
    )
    for result in payload["results"]:
        assert result["status"] == "ok", (result["step"], result["error"])
    assert len(payload["results"][3]["kept"]) == 2
    assert len(payload["results"][4]["kept"]) == 2


def test_an_outcome_with_no_values_is_refused(client):
    response = _run(client, [{"step": "step_pvalue", "params": {}}], file_id=NAN_FILE_ID)
    assert response.status_code == 422, response.text
    assert "no rows have a value for the outcome 'y'" in response.json()["detail"]


def test_a_pooled_run_on_few_outcome_rows_warns(client):
    payload = _ok(client, [{"step": "step_vif", "params": {}}], file_id=FEW_FILE_ID)
    assert any(
        "Only 12 rows have a value for the outcome, fewer than 30" in w for w in payload["warnings"]
    ), payload["warnings"]


def test_a_pooled_run_on_enough_rows_does_not_warn(client):
    payload = _ok(client, [{"step": "step_vif", "params": {}}])
    assert not any("selections from so few rows" in w for w in payload["warnings"])


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def test_a_keep_all_fallback_is_flagged_and_casts_no_vote(client):
    payload = _ok(
        client,
        [
            # No p-value is this small, so the step keeps every column.
            {"step": "step_pvalue", "params": {"threshold": 1e-300}},
            # Nothing is this collinear: every column is kept on its merits.
            {"step": "step_vif", "params": {"threshold": 1e6}},
            {"step": "step_pvalue", "params": {}},
        ],
    )
    fallback, vif, pvalue = payload["results"]
    candidates = payload["candidate_columns"]
    assert fallback["status"] == "ok" and fallback["kept"] == candidates
    assert fallback["kept_all_fallback"] is True
    assert fallback["warnings"][0] == svc._KEPT_ALL_NOTE
    assert vif["kept"] == candidates and vif["kept_all_fallback"] is False
    assert pvalue["kept_all_fallback"] is False and set(pvalue["kept"]) == {"x1", "x2"}
    for row in payload["consensus"]:
        assert row["n_methods"] == 2
        assert "step_pvalue" not in row["kept_by"] or row["column"] in pvalue["kept"]
    x3 = next(row for row in payload["consensus"] if row["column"] == "x3")
    assert x3["kept_by"] == ["step_vif"]


def test_cross_group_consensus_leaves_out_groups_with_only_fallbacks():
    def result(kept, fallback):
        return {"step": "s", "status": "ok", "kept": kept, "kept_all_fallback": fallback}

    groups = [
        {"group": "A", "results": [result(["a", "b"], True)]},
        {"group": "B", "results": [result(["a"], False)]},
    ]
    for entry in groups:
        entry["consensus"] = svc._build_consensus(["a", "b"], entry["results"])
    rows = {r["column"]: r for r in svc._build_cross_group_consensus(["a", "b"], groups)}
    assert rows["a"] == {"column": "a", "n_groups_kept": 1, "n_groups": 1, "kept_in": ["B"]}
    assert rows["b"]["n_groups_kept"] == 0


def test_iv_treatment_and_instruments_are_not_counted_as_kept(client):
    payload = _ok(
        client,
        [
            {
                "step": "step_select_iv",
                "params": {"treatment_col": "x1", "instrument_cols": ["x3", "x4"]},
            }
        ],
    )
    result = payload["results"][0]
    assert result["status"] == "ok", result["error"]
    fixed = {"x1", "x3", "x4"}
    assert not fixed & set(result["kept"]) and not fixed & set(result["dropped"])
    assert set(result["kept"]) | set(result["dropped"]) == {"x2", "cnt"}
    assert any("x1, x3, x4 are fixed inputs of this step" in w for w in result["warnings"])
    for row in payload["consensus"]:
        if row["column"] in fixed:
            assert "step_select_iv" not in row["kept_by"]


def test_random_steps_are_seeded_unless_the_request_sets_a_seed(client):
    method = {"step": "step_filter_rf_importance", "params": {}}
    first = _ok(client, [method, method])["results"]
    second = _ok(client, [method])["results"]
    assert first[0]["scores"] == first[1]["scores"] == second[0]["scores"]
    assert first[0]["kept"] == second[0]["kept"]
    note = "No random_state set; applied random_state=42 so a rerun keeps the same columns."
    assert note in first[0]["warnings"]
    assert "random_state=42" in first[0]["code"]
    seeded = _ok(client, [{"step": "step_filter_rf_importance", "params": {"random_state": 7}}])
    result = seeded["results"][0]
    assert note not in result["warnings"] and "random_state=7" in result["code"]


def test_sandbox_warnings_are_left_out_and_small_scores_stay_ordered(client):
    payload = _ok(
        client,
        [
            {"step": "step_select_permutation", "params": {"n_repeats": 3, "cv_folds": 3}},
            {"step": "step_pvalue", "params": {}},
        ],
    )
    permutation, pvalue = payload["results"]
    assert permutation["status"] == "ok", permutation["error"]
    assert not any("Loky-backed" in w for w in permutation["warnings"])
    # x1 and x2 have p-values far below 1e-6: rounded to 6 decimals they were 0.
    scores = pvalue["scores"]
    assert 0.0 < scores["x1"] < 1e-6 and 0.0 < scores["x2"] < 1e-6
    assert scores["x1"] != scores["x2"]


# ---------------------------------------------------------------------------
# EDA
# ---------------------------------------------------------------------------


def test_eda_vif_leaves_out_the_outcome_and_counts_groups_as_a_field(client):
    url = "/api/feature-selection/eda/{0}".format(FILE_ID)
    response = client.get(url, params={"outcome": OUTCOME, "group_column": "region"})
    assert response.status_code == 200, response.text
    report = response.json()
    assert {row["name"] for row in report["vif"]} == {"x1", "x2", "x3", "x4", "cnt"}
    assert OUTCOME in report["correlation"]["columns"]
    assert report["n_groups"] == 2
    assert not any("groups." in w for w in report["warnings"])

    plain = client.get(url).json()
    assert OUTCOME in {row["name"] for row in plain["vif"]}
    assert plain["n_groups"] is None

    missing = client.get(url, params={"outcome": "nope"})
    assert missing.status_code == 422
