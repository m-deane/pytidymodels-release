"""GET /api/results/{job_id}/tune_landscape labels what kind of number each row is.

A nested tune_grid run stores two kinds of rows in its landscape:

* pooled tuning combinations from the executor (a mean over CV folds, no group,
  no model type), and
* per-group rows rebuilt from ``hyperparam_*`` stats (the fitted model scored on
  one data split).

The Tuning tab facets these by workflow, model type and group, so every row has
to say which kind it is (``source``/``split``) and pooled combos need the model
type that the stats already record for their workflow.

The payload mirrors stored nested result d2fb448b (refinery_margins, Germany +
Norway, rand_forest and boost_tree tuning ``trees``): the values below are the
ones that run produced.
"""

import json
import sys
from pathlib import Path

import pytest

backend_dir = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_dir))

from fastapi.testclient import TestClient  # noqa: E402

import api.routes.results as results_mod  # noqa: E402
from config import settings  # noqa: E402

RF = "formula_1_rand_forest"
BT = "formula_1_boost_tree"


@pytest.fixture
def client(tmp_path, monkeypatch):
    """TestClient backed by a temporary, isolated RESULTS_DIR."""
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", results_dir)
    results_mod._results_cache.clear()

    from main import app

    yield TestClient(app), results_dir

    results_mod._results_cache.clear()


def _write_result(results_dir: Path, job_id: str, payload: dict) -> None:
    with open(results_dir / f"{job_id}.json", "w") as f:
        json.dump(payload, f)


def _pooled_combos() -> list:
    """The six pooled tuning combos of d2fb448b (no model, no group)."""
    rows = [
        (RF, 50, 1120.7406205279929, 27.04848237000735),
        (RF, 125, 1121.411492822139, 26.420392105657765),
        (RF, 200, 1117.7339092594782, 26.37426080866055),
        (BT, 50, 1472.138750398318, 23.493565585479395),
        (BT, 125, 1500.1115218795692, 25.78783756143331),
        (BT, 200, 1500.7990877558998, 25.956725871965478),
    ]
    return [
        {"params": {"trees": trees}, "metric": "rmse", "mean": mean, "std": std, "n": 3, "wflow_id": wf}
        for wf, trees, mean, std in rows
    ]


def _stat(wflow_id: str, model: str, group, metric: str, value, split: str) -> dict:
    return {
        "wflow_id": wflow_id,
        "group": group,
        "metric": metric,
        "value": value,
        "split": split,
        "model": model,
        "model_id": f"{wflow_id} | {model}",
    }


def _stats() -> list:
    """d2fb448b stats: per-group test/train rmse, rand_forest hyperparams, CV rows."""
    rows = []
    for group, train, test in (("Germany", 70.43937572091585, 261.7882044686254), ("Norway", 21.156941777571802, 45.25557968136195)):
        rows.append(_stat(RF, "rand_forest", group, "rmse", train, "train"))
        rows.append(_stat(RF, "rand_forest", group, "rmse", test, "test"))
    for group, train, test in (("Germany", 0.29892598534373915, 277.01772951600793), ("Norway", 0.06981349460851628, 48.44034878903291)):
        rows.append(_stat(BT, "boost_tree", group, "rmse", train, "train"))
        rows.append(_stat(BT, "boost_tree", group, "rmse", test, "test"))
    for group in ("Germany", "Norway"):
        rows.append(_stat(RF, "rand_forest", group, "hyperparam_trees", 500, ""))
        rows.append(_stat(RF, "rand_forest", group, "hyperparam_mtry", 2, ""))
        rows.append(_stat(RF, "rand_forest", group, "hyperparam_min_n", 5, ""))
        rows.append(_stat(RF, "rand_forest", group, "engine", "sklearn", ""))
        rows.append(_stat(BT, "boost_tree", group, "engine", "xgboost", ""))
    rows.append({"model_id": f"{BT} | boost_tree", "wflow_id": BT, "model": "boost_tree", "metric": "rmse", "value": 1491.016453344596, "split": "cv"})
    rows.append({"model_id": f"{RF} | rand_forest", "wflow_id": RF, "model": "rand_forest", "metric": "rmse", "value": 1119.9620075365367, "split": "cv"})
    return rows


def _nested_payload(combos=None, stats=None) -> dict:
    return {
        "outputs": [],
        "coefficients": [],
        "stats": _stats() if stats is None else stats,
        "metadata": {"tuning_method": "tune_grid"},
        "tune_landscape": {
            "combinations": _pooled_combos() if combos is None else combos,
            "available_metrics": ["mae", "mape", "mda", "r_squared", "rmse", "smape"],
            "best_params": {"trees": 200},
            "one_se_params": {"trees": 50},
        },
    }


def _landscape(client, job_id: str) -> dict:
    resp = client.get(f"/api/results/{job_id}/tune_landscape")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["available"] is True
    return body


def test_pooled_combos_get_model_type_and_tuning_source(client):
    tc, results_dir = client
    _write_result(results_dir, "nested-tune", _nested_payload())

    combos = _landscape(tc, "nested-tune")["combinations"]
    pooled = [c for c in combos if c["group"] is None]
    assert len(pooled) == 6
    for c in pooled:
        assert c["source"] == "tuning"
        assert c["split"] is None
        assert c["group"] is None
        expected = "rand_forest" if c["wflow_id"] == RF else "boost_tree"
        assert c["model"] == expected
    assert sorted(round(c["mean"], 2) for c in pooled if c["wflow_id"] == RF) == [1117.73, 1120.74, 1121.41]


def test_per_group_rows_are_final_fit_on_the_test_split(client):
    tc, results_dir = client
    _write_result(results_dir, "nested-tune", _nested_payload())

    combos = _landscape(tc, "nested-tune")["combinations"]
    grouped = {c["group"]: c for c in combos if c["group"] is not None}
    assert set(grouped) == {"Germany", "Norway"}
    for group, rmse in (("Germany", 261.79), ("Norway", 45.26)):
        row = grouped[group]
        assert row["model"] == "rand_forest"
        assert row["wflow_id"] == RF
        assert row["source"] == "final_fit"
        assert row["split"] == "test"
        assert row["metric"] == "rmse"
        assert round(row["mean"], 2) == rmse
        assert row["params"] == {"trees": 500, "mtry": 2, "min_n": 5}


def test_explicit_combo_model_is_kept(client):
    tc, results_dir = client
    combos = _pooled_combos()
    combos[0]["model"] = "ranger_forest"
    _write_result(results_dir, "explicit-model", _nested_payload(combos=combos))

    pooled = [c for c in _landscape(tc, "explicit-model")["combinations"] if c["group"] is None]
    assert pooled[0]["model"] == "ranger_forest"
    assert all(c["model"] == "rand_forest" for c in pooled[1:3])


def test_workflow_with_conflicting_model_types_stays_unlabelled(client):
    tc, results_dir = client
    stats = _stats()
    stats.append(_stat(BT, "lightgbm_tree", "Germany", "mae", 200.0, "test"))
    _write_result(results_dir, "ambiguous-model", _nested_payload(stats=stats))

    pooled = [c for c in _landscape(tc, "ambiguous-model")["combinations"] if c["group"] is None]
    assert all(c["model"] is None for c in pooled if c["wflow_id"] == BT)
    assert all(c["model"] == "rand_forest" for c in pooled if c["wflow_id"] == RF)


def test_fallback_from_stats_marks_every_row_final_fit(client):
    tc, results_dir = client
    payload = _nested_payload()
    del payload["tune_landscape"]
    _write_result(results_dir, "no-landscape", payload)

    combos = _landscape(tc, "no-landscape")["combinations"]
    assert len(combos) == 2
    assert all(c["source"] == "final_fit" for c in combos)
    assert all(c["split"] == "test" for c in combos)
    assert sorted(round(c["mean"], 2) for c in combos) == [45.26, 261.79]


def test_train_split_is_reported_when_no_test_score_exists(client):
    tc, results_dir = client
    stats = [s for s in _stats() if s.get("split") != "test"]
    payload = _nested_payload(stats=stats)
    del payload["tune_landscape"]
    _write_result(results_dir, "train-only", payload)

    combos = _landscape(tc, "train-only")["combinations"]
    assert {c["split"] for c in combos} == {"train"}
    assert sorted(round(c["mean"], 2) for c in combos) == [21.16, 70.44]


# ---------------------------------------------------------------------------
# Missing parameters and per-workflow selections
# ---------------------------------------------------------------------------

LR = "formula_1_linear_reg"


def _standard_legacy_combos() -> list:
    """Standard run c9d202bb (Norway, linear_reg + boost_tree), as results stored
    before the executor skipped absent parameters: each row carries null for the
    parameters the other workflow tunes."""
    linear = [
        (0.001, 0.0, 41.9978),
        (0.001, 0.5, 41.9962),
        (0.001, 1.0, 41.9962),
        (0.03162277660168379, 0.0, 41.9977),
        (0.03162277660168379, 0.5, 41.995),
        (0.03162277660168379, 1.0, 41.9955),
        (1.0, 0.0, 41.9972),
        (1.0, 0.5, 42.0142),
        (1.0, 1.0, 41.9926),
    ]
    rows = [
        {
            "params": {"penalty": p, "mixture": m, "trees": None},
            "metric": "rmse",
            "mean": mean,
            "std": 6.6,
            "n": 3,
            "wflow_id": LR,
        }
        for p, m, mean in linear
    ]
    rows += [
        {
            "params": {"penalty": None, "mixture": None, "trees": float(t)},
            "metric": "rmse",
            "mean": mean,
            "std": 17.6,
            "n": 3,
            "wflow_id": BT,
        }
        for t, mean in ((50, 48.314), (125, 48.3711), (200, 48.3712))
    ]
    return rows


def test_null_parameters_of_stored_results_are_dropped(client):
    tc, results_dir = client
    payload = {
        "outputs": [],
        "coefficients": [],
        "stats": [],
        "metadata": {"tuning_method": "tune_grid"},
        "tune_landscape": {
            "combinations": _standard_legacy_combos(),
            "available_metrics": ["rmse"],
            "best_params": {"penalty": 1.0, "mixture": 1.0},
            "one_se_params": {"penalty": 0.001, "mixture": 0.0},
        },
    }
    _write_result(results_dir, "standard-legacy", payload)

    body = _landscape(tc, "standard-legacy")
    by_wflow = {}
    for c in body["combinations"]:
        assert None not in c["params"].values(), c
        by_wflow.setdefault(c["wflow_id"], set()).add(frozenset(c["params"]))
    assert by_wflow == {LR: {frozenset({"penalty", "mixture"})}, BT: {frozenset({"trees"})}}
    # Nothing records which workflow the stored pick came from.
    assert body["best_wflow_id"] is None
    assert body["one_se_wflow_id"] is None
    assert body["selections"] == []


def test_per_workflow_selections_are_passed_through(client):
    tc, results_dir = client
    payload = _nested_payload()
    selections = [
        {"wflow_id": RF, "best_params": {"trees": 200}, "one_se_params": {"trees": 50}},
        {"wflow_id": BT, "best_params": {"trees": 50}, "one_se_params": {"trees": 50}},
    ]
    payload["tune_landscape"].update(
        {"best_wflow_id": RF, "one_se_wflow_id": RF, "selections": selections}
    )
    _write_result(results_dir, "nested-selections", payload)

    body = _landscape(tc, "nested-selections")
    assert body["best_params"] == {"trees": 200}
    assert body["best_wflow_id"] == RF
    assert body["one_se_wflow_id"] == RF
    assert body["selections"] == selections
