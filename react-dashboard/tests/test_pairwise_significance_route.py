"""GET /api/results/{job}/diebold-mariano: pairwise significance on test-split predictions.

Two real runs on ``_md/__data/refinery_margins.csv`` (values untouched), made by
the executor ``/api/workflow/run`` uses:

- a standard run on Denmark with ``linear_reg``, ``rand_forest`` and ``arima_reg``;
- a nested run on Algeria and Denmark with ``linear_reg`` and ``rand_forest``.

Every statistic the route returns is checked against ``py_yardstick.dm_test``
called directly on the same test rows, paired by date here with pandas. The
refusal cases use the same real results: two of them with rows of one model
removed or copied, so the request cannot be computed.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402
from py_yardstick import dm_test  # noqa: E402
from services.workflow_executor import WorkflowExecutor  # noqa: E402

DATA = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)
COUNTRIES = ["Algeria", "Denmark"]

STANDARD_JOB = "0b7e3c1a-2d4f-4a6b-8c9d-1e2f3a4b5c61"
NESTED_JOB = "0b7e3c1a-2d4f-4a6b-8c9d-1e2f3a4b5c62"
FEWER_ROWS_JOB = "0b7e3c1a-2d4f-4a6b-8c9d-1e2f3a4b5c63"
SAME_PREDICTIONS_JOB = "0b7e3c1a-2d4f-4a6b-8c9d-1e2f3a4b5c64"

LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}
FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 50},
}
ARIMA = {"name": "ARIMA", "model_type": "arima_reg", "engine": "statsmodels", "params": {}}


def _config(models: list, nested: bool) -> dict:
    roles = {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS}
    if nested:
        roles["group"] = "country"
    return {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": models,
        "workflow_set": {
            "mode": "cross",
            "fit_mode": "nested" if nested else "standard",
            "per_group_prep": True,
        },
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


def _run(out: Path, data: pd.DataFrame, name: str, config: dict, job_id: str) -> dict:
    path = out / f"{name}.csv"
    data.to_csv(path, index=False)
    executor = WorkflowExecutor(data_path=str(path), config=config, results_dir=out)
    saved = executor.save_results(executor.execute(), job_id)
    return json.loads(Path(saved).read_text())


@pytest.fixture(scope="module")
def jobs(tmp_path_factory) -> dict:
    """Run the two jobs once; derive the two refusal jobs from the standard one."""
    out = tmp_path_factory.mktemp("significance")
    raw = pd.read_csv(DATA)
    panel = raw[raw["country"].isin(COUNTRIES)].reset_index(drop=True)
    denmark = raw[raw["country"] == "Denmark"].reset_index(drop=True)

    standard = _run(out, denmark, "denmark", _config([LINEAR, FOREST, ARIMA], False), STANDARD_JOB)
    nested = _run(out, panel, "panel", _config([LINEAR, FOREST], True), NESTED_JOB)

    ids = _model_ids(standard)
    linear, forest = ids["linear_reg"], ids["rand_forest"]

    # The forest loses its last five test rows: the models are scored on different rows.
    fewer = copy.deepcopy(standard)
    forest_test = [o for o in fewer["outputs"] if o["split"] == "test" and o["model_id"] == forest]
    dropped = {id(o) for o in forest_test[-5:]}
    fewer["outputs"] = [o for o in fewer["outputs"] if id(o) not in dropped]
    (out / f"{FEWER_ROWS_JOB}.json").write_text(json.dumps(fewer))

    # The forest's test predictions are replaced by the linear model's.
    same = copy.deepcopy(standard)
    by_date = {
        o["date"]: o["fitted"]
        for o in same["outputs"]
        if o["split"] == "test" and o["model_id"] == linear
    }
    for o in same["outputs"]:
        if o["split"] == "test" and o["model_id"] == forest:
            o["fitted"] = by_date[o["date"]]
    (out / f"{SAME_PREDICTIONS_JOB}.json").write_text(json.dumps(same))

    return {"dir": out, "standard": standard, "nested": nested}


def _model_ids(results: dict) -> dict:
    """``{model type: model_id}`` of a run, from its stats rows."""
    ids = {}
    for row in results["stats"]:
        if row.get("model") and row.get("model_id"):
            ids.setdefault(row["model"], row["model_id"])
    return ids


@pytest.fixture
def client(jobs, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", jobs["dir"])
    results_mod._results_cache.clear()
    from main import app

    yield TestClient(app)
    results_mod._results_cache.clear()


def _library(results: dict, model_a: str, model_b: str, group=None, h=1, loss="squared") -> dict:
    """``dm_test`` called directly on the two models' test errors, paired by date."""
    frame = pd.DataFrame([o for o in results["outputs"] if o["split"] == "test"])
    if group is not None:
        frame = frame[frame["group"] == group]
    a = frame[frame["model_id"] == model_a].set_index("date")
    b = frame[frame["model_id"] == model_b].set_index("date")
    assert len(a) and a.index.is_unique and set(a.index) == set(b.index)
    order = sorted(a.index, key=pd.Timestamp)
    e_a = (a.loc[order, "actuals"] - a.loc[order, "fitted"]).to_numpy()
    e_b = (b.loc[order, "actuals"] - b.loc[order, "fitted"]).to_numpy()
    table = dm_test(e_a, e_b, h=h, loss=loss, hln=True, alternative="two-sided")
    return dict(zip(table["metric"], table["value"]))


def _get(client, job_id: str, **params):
    return client.get(f"/api/results/{job_id}/diebold-mariano", params=params)


# ---------------------------------------------------------------------------
# The statistic is the library's
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extra, h, loss",
    [({}, 1, "squared"), ({"h": 6}, 6, "squared"), ({"h": 3, "loss": "absolute"}, 3, "absolute")],
)
def test_statistic_and_p_value_equal_the_library_on_the_same_predictions(
    client, jobs, extra, h, loss
):
    ids = _model_ids(jobs["standard"])
    a, b = ids["linear_reg"], ids["rand_forest"]
    response = _get(client, STANDARD_JOB, model_a=a, model_b=b, **extra)
    assert response.status_code == 200, response.text
    body = response.json()
    expected = _library(jobs["standard"], a, b, h=h, loss=loss)

    assert math.isfinite(body["statistic"]) and math.isfinite(body["p_value"])
    assert body["statistic"] == pytest.approx(expected["dm_statistic"], rel=1e-12)
    assert body["p_value"] == pytest.approx(expected["p_value"], rel=1e-12)
    assert body["mean_loss_diff"] == pytest.approx(expected["mean_loss_diff"], rel=1e-12)
    assert body["n"] == int(expected["n"]) == 39
    assert (body["h"], body["loss"], body["hln"]) == (h, loss, True)
    assert (body["split"], body["paired_on"], body["group"]) == ("test", "date", None)

    lower = a if body["mean_loss_a"] < body["mean_loss_b"] else b
    assert body["lower_loss_model"] == lower
    assert body["mean_loss_a"] - body["mean_loss_b"] == pytest.approx(body["mean_loss_diff"])
    assert body["significant"] == (body["p_value"] < 0.05)
    if body["significant"]:
        assert body["reading"].startswith(f"{lower} is significantly more accurate")
    else:
        assert body["reading"].startswith("No significant difference at 5%")


def test_default_h_is_one_for_models_that_predict_each_row(client, jobs):
    ids = _model_ids(jobs["standard"])
    body = _get(client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"]).json()
    assert body["h"] == body["default_h"] == 1
    assert set(body["forecast_kinds"].values()) == {"row"}


def test_default_h_is_one_for_a_model_that_forecasts_the_window_with_a_note(client, jobs):
    ids = _model_ids(jobs["standard"])
    a, b = ids["arima_reg"], ids["linear_reg"]

    # The old default (h = the 39-row window) needed 78 pairs and was always
    # refused. The default is now 1, computed, with a note on the overlap.
    response = _get(client, STANDARD_JOB, model_a=a, model_b=b)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["h"] == body["default_h"] == 1
    assert body["forecast_kinds"][a] == "window"
    expected = _library(jobs["standard"], a, b, h=1)
    assert body["statistic"] == pytest.approx(expected["dm_statistic"], rel=1e-12)
    assert body["p_value"] == pytest.approx(expected["p_value"], rel=1e-12)
    note = body["overlap_note"]
    assert note and "forecasts the whole test window" in note and "up to 19" in note

    # A larger h the user typed is computed, and equals the library.
    body = _get(client, STANDARD_JOB, model_a=a, model_b=b, h=2).json()
    expected = _library(jobs["standard"], a, b, h=2)
    assert body["default_h"] == 1 and body["h"] == 2
    assert body["statistic"] == pytest.approx(expected["dm_statistic"], rel=1e-12)
    assert body["p_value"] == pytest.approx(expected["p_value"], rel=1e-12)

    # An h too large for the window is refused, without the old default's reason.
    refused = _get(client, STANDARD_JOB, model_a=a, model_b=b, h=39)
    assert refused.status_code == 422
    assert "h = 39 needs at least 78" in refused.json()["detail"]


def test_row_models_carry_no_overlap_note(client, jobs):
    ids = _model_ids(jobs["standard"])
    body = _get(client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"]).json()
    assert body["overlap_note"] is None


# ---------------------------------------------------------------------------
# Grouped runs
# ---------------------------------------------------------------------------


def test_a_grouped_run_requires_a_group(client, jobs):
    ids = _model_ids(jobs["nested"])
    response = _get(client, NESTED_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"])
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "Choose a group" in detail and "Algeria, Denmark" in detail


def test_a_grouped_run_tests_only_the_chosen_group(client, jobs):
    ids = _model_ids(jobs["nested"])
    a, b = ids["linear_reg"], ids["rand_forest"]
    bodies = {}
    # Both countries share every date, so the date-boundary 80% cut gives each 39 test rows.
    for group, n in (("Algeria", 39), ("Denmark", 39)):
        response = _get(client, NESTED_JOB, model_a=a, model_b=b, group=group)
        assert response.status_code == 200, response.text
        body = bodies[group] = response.json()
        expected = _library(jobs["nested"], a, b, group=group)
        assert (body["group"], body["n"]) == (group, n)
        assert body["statistic"] == pytest.approx(expected["dm_statistic"], rel=1e-12)
        assert body["p_value"] == pytest.approx(expected["p_value"], rel=1e-12)
    assert bodies["Algeria"]["statistic"] != bodies["Denmark"]["statistic"]


def test_an_unknown_group_is_a_404_and_a_group_on_an_ungrouped_run_is_refused(client, jobs):
    nested_ids = _model_ids(jobs["nested"])
    unknown = _get(
        client,
        NESTED_JOB,
        model_a=nested_ids["linear_reg"],
        model_b=nested_ids["rand_forest"],
        group="Norway",
    )
    assert unknown.status_code == 404
    assert "Norway" in unknown.json()["detail"]

    ids = _model_ids(jobs["standard"])
    ungrouped = _get(
        client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"], group="Denmark"
    )
    assert ungrouped.status_code == 422
    assert "no groups" in ungrouped.json()["detail"]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_too_few_predictions_for_the_horizon_is_refused(client, jobs):
    ids = _model_ids(jobs["standard"])
    response = _get(
        client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"], h=20
    )
    assert response.status_code == 422
    assert "h = 20 needs at least 40 paired test predictions and this pair has 39" in (
        response.json()["detail"]
    )


def test_a_horizon_above_the_work_limit_is_refused(client, jobs, monkeypatch):
    """pairs x h above the limit is refused, and the message names an h that fits."""
    import services.pairwise_significance as significance

    ids = _model_ids(jobs["standard"])
    monkeypatch.setattr(significance, "MAX_PAIR_LAG_WORK", 100)
    refused = _get(client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"], h=3)
    assert refused.status_code == 422
    assert "pairs x h = 117, limit 100" in refused.json()["detail"]
    assert "Lower h to 2 or less" in refused.json()["detail"]
    allowed = _get(client, STANDARD_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"], h=2)
    assert allowed.status_code == 200


def test_models_scored_on_different_rows_are_refused(client, jobs):
    ids = _model_ids(jobs["standard"])
    response = _get(client, FEWER_ROWS_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"])
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "scored on different test rows" in detail
    assert "39 predictions" in detail and "34" in detail


def test_identical_predictions_are_refused(client, jobs):
    ids = _model_ids(jobs["standard"])
    response = _get(
        client, SAME_PREDICTIONS_JOB, model_a=ids["linear_reg"], model_b=ids["rand_forest"]
    )
    assert response.status_code == 422
    assert "identical predictions on all 39 test rows" in response.json()["detail"]


def test_bad_requests_are_refused(client, jobs):
    ids = _model_ids(jobs["standard"])
    a, b = ids["linear_reg"], ids["rand_forest"]
    assert _get(client, STANDARD_JOB, model_a=a, model_b=a).status_code == 400
    assert _get(client, STANDARD_JOB, model_a=a, model_b="no_such_model").status_code == 404
    assert _get(client, STANDARD_JOB, model_a=a, model_b=b, loss="huber").status_code == 400
    assert _get(client, STANDARD_JOB, model_a=a, model_b=b, h=0).status_code == 422
    assert _get(client, STANDARD_JOB, model_a=a).status_code == 422
    missing_job = "0b7e3c1a-2d4f-4a6b-8c9d-1e2f3a4b5c6f"
    assert _get(client, missing_job, model_a=a, model_b=b).status_code == 404


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_options_list_the_models_groups_and_forecast_kinds(client, jobs):
    standard = client.get(f"/api/results/{STANDARD_JOB}/diebold-mariano/options").json()
    ids = _model_ids(jobs["standard"])
    by_id = {m["model_id"]: m for m in standard["models"]}
    assert set(by_id) == set(ids.values())
    assert by_id[ids["linear_reg"]]["forecast_kind"] == "row"
    assert by_id[ids["arima_reg"]]["forecast_kind"] == "window"
    assert by_id[ids["rand_forest"]]["n_test"] == {"": 39}
    assert standard["groups"] == [] and standard["group_required"] is False

    nested = client.get(f"/api/results/{NESTED_JOB}/diebold-mariano/options").json()
    assert nested["groups"] == COUNTRIES and nested["group_required"] is True
    assert all(m["n_test"] == {"Algeria": 39, "Denmark": 39} for m in nested["models"])


# ---------------------------------------------------------------------------
# Every pair at once, Holm-adjusted
# ---------------------------------------------------------------------------


def _matrix(client, job_id: str, **params):
    return client.get(f"/api/results/{job_id}/diebold-mariano/matrix", params=params)


def _holm_by_hand(p_values: list) -> list:
    """Holm's step-down adjustment, written out from its definition."""
    m = len(p_values)
    ranked = sorted(range(m), key=lambda i: p_values[i])
    out = [None] * m
    for position, index in enumerate(ranked):
        scaled = [min(1.0, (m - k) * p_values[ranked[k]]) for k in range(position + 1)]
        out[index] = max(scaled)
    return out


def test_holm_adjustment_matches_the_definition():
    from services.pairwise_significance import holm_adjust

    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([0.02]) == pytest.approx([0.02])
    assert holm_adjust([]) == []


def test_matrix_tests_every_pair_and_adjusts_over_the_pairs_tested(client, jobs):
    response = _matrix(client, STANDARD_JOB)
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["models"]) == 3
    assert body["adjustment"] == "holm" and body["h"] == 1 and body["loss"] == "squared"
    assert body["n_tested"] == 3 and body["n_refused"] == 0
    assert {(p["model_a"], p["model_b"]) for p in body["pairs"]} == {
        (a, b) for i, a in enumerate(body["models"]) for b in body["models"][i + 1 :]
    }
    raw = []
    for pair in body["pairs"]:
        one = _get(client, STANDARD_JOB, model_a=pair["model_a"], model_b=pair["model_b"]).json()
        assert pair["statistic"] == pytest.approx(one["statistic"], rel=1e-12)
        assert pair["p_value"] == pytest.approx(one["p_value"], rel=1e-12)
        assert pair["n"] == one["n"]
        assert pair["lower_loss_model"] == one["lower_loss_model"]
        assert pair["overlap_note"] == one["overlap_note"]
        raw.append(one["p_value"])
    expected = _holm_by_hand(raw)
    for pair, adjusted in zip(body["pairs"], expected):
        assert pair["p_adjusted"] == pytest.approx(adjusted, rel=1e-12)
        assert pair["p_adjusted"] >= pair["p_value"]
        assert pair["significant"] is (adjusted < 0.05)
    # Three tests: the smallest raw p-value is multiplied by three (capped at 1).
    assert min(p["p_adjusted"] for p in body["pairs"]) == pytest.approx(min(1.0, 3 * min(raw)))


def test_matrix_gives_a_refused_pair_its_reason_and_no_number(client, jobs):
    ids = _model_ids(jobs["standard"])
    forest = ids["rand_forest"]
    body = _matrix(client, FEWER_ROWS_JOB).json()
    assert body["n_tested"] == 1 and body["n_refused"] == 2
    for pair in body["pairs"]:
        if forest in (pair["model_a"], pair["model_b"]):
            assert pair["status"] == "refused"
            assert "scored on different test rows" in pair["reason"]
            assert not {"statistic", "p_value", "p_adjusted", "significant"} & set(pair)
        else:
            # The one pair tested is the only test, so nothing is multiplied.
            assert pair["status"] == "tested"
            assert pair["p_adjusted"] == pytest.approx(pair["p_value"], rel=1e-12)

    same = _matrix(client, SAME_PREDICTIONS_JOB).json()
    refused = [p for p in same["pairs"] if p["status"] == "refused"]
    assert len(refused) == 1 and "identical predictions" in refused[0]["reason"]
    tested = [p for p in same["pairs"] if p["status"] == "tested"]
    assert [p["p_adjusted"] for p in tested] == pytest.approx(
        _holm_by_hand([p["p_value"] for p in tested]), rel=1e-12
    )


def test_matrix_refuses_a_pair_with_too_few_rows_for_the_horizon(client, jobs):
    body = _matrix(client, STANDARD_JOB, h=25).json()
    assert body["n_tested"] == 0 and body["n_refused"] == 3
    assert all("Not enough test rows for this h" in p["reason"] for p in body["pairs"])


def test_matrix_never_pools_groups(client, jobs):
    missing = _matrix(client, NESTED_JOB)
    assert missing.status_code == 422 and "Choose a group" in missing.json()["detail"]
    assert _matrix(client, NESTED_JOB, group="Norway").status_code == 404

    body = _matrix(client, NESTED_JOB, group="Denmark").json()
    assert body["group"] == "Denmark" and len(body["pairs"]) == 1
    pair = body["pairs"][0]
    one = _get(
        client, NESTED_JOB, model_a=pair["model_a"], model_b=pair["model_b"], group="Denmark"
    ).json()
    assert pair["p_value"] == pytest.approx(one["p_value"], rel=1e-12)
    assert pair["p_adjusted"] == pytest.approx(one["p_value"], rel=1e-12)


def test_matrix_bounds_its_input(client, jobs, monkeypatch):
    import services.pairwise_significance as service

    assert _matrix(client, STANDARD_JOB, loss="cubic").status_code == 400
    assert _matrix(client, STANDARD_JOB, h=0).status_code == 422
    assert _matrix(client, "no-such-job").status_code == 404

    monkeypatch.setattr(service, "MAX_MATRIX_MODELS", 2)
    too_many = _matrix(client, STANDARD_JOB)
    assert too_many.status_code == 422
    assert "at most 2 models" in too_many.json()["detail"]

    monkeypatch.setattr(service, "MAX_MATRIX_MODELS", 12)
    monkeypatch.setattr(service, "MAX_PAIR_LAG_WORK", 100)
    too_much = _matrix(client, STANDARD_JOB)
    assert too_much.status_code == 422
    assert "too much work" in too_much.json()["detail"]
    assert "Traceback" not in too_much.text
