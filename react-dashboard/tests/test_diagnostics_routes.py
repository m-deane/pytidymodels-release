"""W2-H: model diagnostics, ensembles, PFI feature level and new metrics.

Real fits on seeded synthetic data are persisted with joblib exactly where the
executor writes them (``{job}_fitted.pkl`` / ``{job}_testdata.parquet``).
Every endpoint result is compared against a direct library call.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import diagnostics as diag_route  # noqa: E402
from api.routes import stacks as stacks_route  # noqa: E402
from api.routes import whatif as whatif_route  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import (  # noqa: E402
    decision_tree,
    glm,
    influence_outliers,
    linear_reg,
    rand_forest,
)
from py_workflows import workflow  # noqa: E402

JOB = "diag_job"


def _frame(n: int = 90, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    region = rng.choice(["north", "south", "east"], size=n)
    y = 2.0 * x1 - 1.0 * x2 + np.where(region == "north", 1.5, 0.0) + rng.normal(0, 0.5, n)
    y[5] += 8.0  # one clear outlier
    return pd.DataFrame({"x1": x1, "x2": x2, "region": region, "y": y})


@pytest.fixture(scope="module")
def data():
    frame = _frame()
    return frame.iloc[:70].reset_index(drop=True), frame.iloc[70:].reset_index(drop=True)


@pytest.fixture(scope="module")
def fits(data):
    train, test = data
    warnings.simplefilter("ignore")
    lin = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train).evaluate(test)
    tree = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(decision_tree(tree_depth=3).set_mode("regression"))
        .fit(train)
        .evaluate(test)
    )
    forest = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(rand_forest(trees=7).set_mode("regression"))
        .fit(train)
        .evaluate(test)
    )
    binary = train.assign(yb=(train["y"] > 0).astype(int))
    logit = workflow().add_formula("yb ~ x1 + x2").add_model(glm(family="binomial")).fit(binary)
    return {"lin": lin, "tree": tree, "forest": forest, "logit": logit}


@pytest.fixture
def client(fits, data, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    joblib.dump(fits, tmp_path / f"{JOB}_fitted.pkl")
    data[1].to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    app = FastAPI()
    app.include_router(diag_route.router, prefix="/api/diagnostics")
    app.include_router(stacks_route.router, prefix="/api/stacks")
    app.include_router(whatif_route.router, prefix="/api/whatif")
    yield TestClient(app)
    whatif_route._fitted_wf_cache.clear()


def _post(client, path, **body):
    return client.post(path, json={"workflow_id": JOB, **body})


# ---------------------------------------------------------------- capabilities


def test_capabilities_reports_influence_and_rules(client):
    lin = _post(client, "/api/diagnostics/capabilities", model_id="lin").json()
    assert lin["model_type"] == "linear_reg"
    assert lin["has_influence"] is True and lin["supports_rules"] is False
    assert set(lin["splits"]) == {"train", "test"}

    forest = _post(client, "/api/diagnostics/capabilities", model_id="forest").json()
    assert forest["supports_rules"] is True and forest["has_influence"] is False
    assert forest["n_trees"] == 7


def test_capabilities_unknown_model_is_404(client):
    assert _post(client, "/api/diagnostics/capabilities", model_id="nope").status_code == 404


# ------------------------------------------------------------------- influence


def test_influence_matches_influence_outliers(client, fits):
    response = _post(client, "/api/diagnostics/influence", model_id="lin")
    assert response.status_code == 200, response.text
    body = response.json()
    direct = influence_outliers(fits["lin"])
    assert body["n"] == 70
    assert body["n_flagged"] == len(direct)
    assert {row["row"] for row in body["flagged"]} == set(
        int(i) for i in direct.index
    ), "flagged rows keep their train positions"
    assert 5 in {row["row"] for row in body["flagged"]}, "the planted outlier is flagged"
    outputs = fits["lin"].extract_outputs()[0]
    train = outputs[outputs["split"] == "train"].reset_index(drop=True)
    assert [p["cooks_d"] for p in body["points"]] == pytest.approx(train["cooks_d"].tolist())
    assert sum(p["flagged"] for p in body["points"]) == body["n_flagged"]


def test_influence_thresholds_are_forwarded(client, fits):
    body = _post(
        client,
        "/api/diagnostics/influence",
        model_id="lin",
        cooks_threshold=None,
        resid_threshold=None,
        leverage_threshold="2p/n",
    ).json()
    direct = influence_outliers(
        fits["lin"], cooks_threshold=None, resid_threshold=None, leverage_threshold="2p/n"
    )
    assert body["n_flagged"] == len(direct)
    assert all(row["flag_leverage"] for row in body["flagged"])


def test_influence_rejects_tree_models(client):
    response = _post(client, "/api/diagnostics/influence", model_id="tree")
    assert response.status_code == 400
    assert "linear_reg and glm" in response.json()["detail"]


# ---------------------------------------------------------------------- curves


def test_regression_curves_match_py_yardstick(client, fits):
    from py_yardstick import curves

    body = _post(client, "/api/diagnostics/curves", model_id="lin", split="test", seed=3).json()
    assert body["mode"] == "regression" and body["n"] == 20
    assert not body["errors"], body["errors"]
    outputs = fits["lin"].extract_outputs()[0]
    test = outputs[outputs["split"] == "test"]
    truth, est = test["actuals"].to_numpy(), test["fitted"].to_numpy()

    rec = curves.rec_curve(truth, est)
    assert body["curves"]["rec"]["attrs"]["aoc"] == pytest.approx(rec.attrs["aoc"])
    assert [p["accuracy"] for p in body["curves"]["rec"]["points"]] == pytest.approx(
        rec["accuracy"].tolist()
    )
    hn = curves.halfnormal(truth - est, n_sim=99, seed=3)
    assert [p["upper"] for p in body["curves"]["halfnormal"]["points"]] == pytest.approx(
        hn["upper"].tolist()
    )
    for name in ("rroc", "gain", "lift", "ecdf"):
        assert body["curves"][name]["points"], name
    trend = curves.trend_score(truth - est, estimate=est)
    assert [r["value"] for r in body["trend_score"]] == pytest.approx(trend["value"].tolist())


def test_binary_outcome_gets_pr_curve_and_auprc(client, fits):
    from py_yardstick import curves

    body = _post(client, "/api/diagnostics/curves", model_id="logit", split="train").json()
    assert body["mode"] == "binary"
    outputs = fits["logit"].extract_outputs()[0]
    truth = outputs["actuals"].astype(int).to_numpy()
    expected = curves.auprc(truth, outputs["fitted"].to_numpy())["value"].iloc[0]
    assert body["auprc"] == pytest.approx(expected)
    assert {"pr", "gain", "lift"} <= set(body["curves"])


def test_curves_reject_bad_split(client):
    assert _post(client, "/api/diagnostics/curves", model_id="lin", split="x").status_code == 400


# ----------------------------------------------------------------------- rules


def test_rules_for_a_single_tree_match_extract_rules(client, fits):
    from py_interpret import active_predictors, extract_rules

    body = _post(client, "/api/diagnostics/rules", model_id="tree").json()
    direct = extract_rules(fits["tree"])
    assert body["n_rules"] == len(direct)
    assert {r["rule"] for r in body["rules"]} == set(direct["rule"])
    assert body["active_predictors"] == active_predictors(fits["tree"])


def test_rules_select_a_forest_member(client, fits):
    from py_interpret import extract_rules

    body = _post(client, "/api/diagnostics/rules", model_id="forest", tree=4).json()
    assert body["tree"] == 4 and body["n_trees"] == 7
    assert {r["rule"] for r in body["rules"]} == set(extract_rules(fits["forest"], tree=4)["rule"])
    bad = _post(client, "/api/diagnostics/rules", model_id="forest", tree=99)
    assert bad.status_code == 400


def test_rules_reject_linear_models(client):
    assert _post(client, "/api/diagnostics/rules", model_id="lin").status_code == 400


# ------------------------------------------------------------------- ensembles


def test_simple_median_ensemble_matches_library(client, fits, data):
    from py_stacks import SimpleEnsemble

    train, test = data
    body = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree", "forest"],
        kind="simple",
        type="median",
    ).json()
    assert body["eval_split"] == "test"
    direct = SimpleEnsemble(
        models={k: fits[k] for k in ("lin", "tree", "forest")}, type="median"
    ).predict(test)
    assert [p[".pred"] for p in body["predictions"]] == pytest.approx(direct[".pred"].tolist())
    assert 0.0 <= body["interval"]["coverage"] <= 1.0
    assert len(body["member_metrics"]) == 3
    assert body["ensemble_metrics"]["n"] == 20


def test_weighted_ensemble_rejects_median_weights(client):
    response = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree"],
        kind="simple",
        type="median",
        weights={"lin": 0.7, "tree": 0.3},
    )
    assert response.status_code == 400


@pytest.mark.parametrize("meta", ["elastic_net", "rand_forest"])
def test_stack_with_meta_learner(client, meta):
    body = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree"],
        kind="stack",
        meta_learner=meta,
        v=3,
    )
    assert body.status_code == 200, body.text
    out = body.json()
    assert out["meta_learner"] == meta
    assert out["ensemble_metrics"]["rmse"] is not None
    if meta == "elastic_net":
        assert out["weights"], "linear blends report member weights"
    else:
        assert out["weights"] == [] and out["warnings"]


def test_ensemble_needs_two_models(client):
    assert (
        _post(client, "/api/stacks/ensemble", model_ids=["lin"], kind="simple").status_code == 400
    )


def test_nested_ensemble_without_nested_fits_is_422(client):
    response = _post(client, "/api/stacks/ensemble", model_ids=["lin", "tree"], kind="nested")
    assert response.status_code == 422


def test_nested_ensemble_per_group(client, tmp_path):
    from py_stacks import NestedEnsemble

    frame = _frame(n=260, seed=11)
    frame = frame[frame["region"] != "east"].reset_index(drop=True)
    train = frame.groupby("region").head(50).reset_index(drop=True)
    test = frame.drop(frame.groupby("region").head(50).index).reset_index(drop=True)
    nested = {
        "lin": workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg())
        .fit_nested(train, group_col="region", min_group_size=10),
        "tree": workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(decision_tree(tree_depth=2).set_mode("regression"))
        .fit_nested(train, group_col="region", min_group_size=10),
    }
    joblib.dump(nested, tmp_path / f"{JOB}_nested.pkl")
    test.to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    body = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree"],
        kind="nested",
        nested_type="weighted",
    )
    assert body.status_code == 200, body.text
    out = body.json()
    direct = NestedEnsemble(models=nested, type="weighted", test_data=test).get_model_weights()
    assert len(out["weights"]) == len(direct)
    groups = {row["region"] for row in out["accuracy"]}
    assert groups == {"north", "south"}


def _nested_job(tmp_path):
    """Nested linear + tree fits of a dated two-region panel, saved as a job."""
    frame = _frame(n=260, seed=11)
    frame = frame[frame["region"] != "east"].reset_index(drop=True)
    frame["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(
        frame.groupby("region").cumcount(), unit="D"
    )
    train = frame.groupby("region").head(50).reset_index(drop=True)
    test = frame.drop(frame.groupby("region").head(50).index).reset_index(drop=True)
    nested = {
        "lin": workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg())
        .fit_nested(train, group_col="region", min_group_size=10),
        "tree": workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(decision_tree(tree_depth=2).set_mode("regression"))
        .fit_nested(train, group_col="region", min_group_size=10),
    }
    joblib.dump(nested, tmp_path / f"{JOB}_nested.pkl")
    # Stored out of time order: the split must follow the dates, not the rows.
    test.iloc[::-1].to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    return nested, test


def test_nested_weighted_ensemble_scores_rows_that_did_not_rank_it(client, tmp_path):
    from py_stacks import NestedEnsemble

    nested, test = _nested_job(tmp_path)
    out = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree"],
        kind="nested",
        nested_type="weighted",
    ).json()

    ranking, scored = [], []
    for _, rows in test.groupby("region", sort=False):
        rows = rows.sort_values("date")
        ranking.append(rows.iloc[: len(rows) // 2])
        scored.append(rows.iloc[len(rows) // 2 :])
    ranking, scored = pd.concat(ranking), pd.concat(scored)
    assert set(ranking.index).isdisjoint(scored.index)
    assert ranking.groupby("region")["date"].max().lt(scored.groupby("region")["date"].min()).all()

    direct = NestedEnsemble(models=nested, type="weighted", test_data=ranking)
    expected_weights = direct.get_model_weights()
    got_weights = pd.DataFrame(out["weights"])
    merged = expected_weights.merge(got_weights, on=["region", "model"], suffixes=("", "_api"))
    assert len(merged) == len(expected_weights)
    np.testing.assert_allclose(merged["weight"], merged["weight_api"])

    expected_accuracy = direct.accuracy(scored)
    got_accuracy = pd.DataFrame(out["accuracy"])
    merged = expected_accuracy.merge(got_accuracy, on=["region", "model"], suffixes=("", "_api"))
    assert len(merged) == len(expected_accuracy)
    np.testing.assert_allclose(merged["rmse"], merged["rmse_api"])
    assert set(merged["n"]) == set(scored.groupby("region").size())

    assert out["selection"] == {
        "ranked_on": "earlier_half",
        "n_ranking_rows": len(ranking),
        "n_scored_rows": len(scored),
    }
    assert out["warnings"] == []


def test_nested_average_ensemble_scores_every_test_row(client, tmp_path):
    _, test = _nested_job(tmp_path)
    out = _post(
        client,
        "/api/stacks/ensemble",
        model_ids=["lin", "tree"],
        kind="nested",
        nested_type="average",
    ).json()
    assert out["selection"] == {
        "ranked_on": None,
        "n_ranking_rows": 0,
        "n_scored_rows": len(test),
    }
    ensemble_rows = [row for row in out["accuracy"] if row["model"] == "ensemble"]
    assert sum(row["n"] for row in ensemble_rows) == len(test)


def test_ensemble_run_mode_reports_the_recorded_fit_mode(client, tmp_path):
    import json

    (tmp_path / f"{JOB}.json").write_text(json.dumps({"metadata": {"fit_mode": "global"}}))
    from api.routes import results as results_route

    results_route._results_cache.pop(JOB, None)
    body = client.get(f"/api/stacks/ensemble/run-mode/{JOB}").json()
    assert body == {"fit_mode": "global", "per_group_fits": False}
    results_route._results_cache.pop(JOB, None)


def test_ensemble_run_mode_falls_back_to_saved_per_group_fits(client, tmp_path):
    from api.routes import results as results_route

    _nested_job(tmp_path)
    results_route._results_cache.pop(JOB, None)
    body = client.get(f"/api/stacks/ensemble/run-mode/{JOB}").json()
    assert body == {"fit_mode": "nested", "per_group_fits": True}


# ------------------------------------------------------------- PFI feature level


@pytest.fixture
def recipe_client(data, tmp_path, monkeypatch):
    from py_recipes import Recipe

    train, _ = data
    rec = Recipe(formula="y ~ .", template=train).step_dummy(["region"])
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    joblib.dump({"rec": fit}, tmp_path / f"{JOB}_fitted.pkl")
    app = FastAPI()
    app.include_router(whatif_route.router, prefix="/api/whatif")
    yield TestClient(app)
    whatif_route._fitted_wf_cache.clear()


def _pfi(client, **extra):
    response = client.post(
        "/api/whatif/sensitivity",
        json={"workflow_id": JOB, "model_id": "rec", "method": "pfi", **extra},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_pfi_original_level_rolls_dummies_up(recipe_client):
    body = _pfi(recipe_client, feature_level="original")
    features = {row["feature"] for row in body["scores"]}
    assert body["feature_level"] == "original"
    assert "region" in features
    assert not any(f.startswith("region_") for f in features)


def test_pfi_derived_level_without_rollup_lists_dummy_columns(recipe_client):
    body = _pfi(recipe_client, feature_level="derived", rollup=False)
    features = {row["feature"] for row in body["scores"]}
    assert body["feature_level"] == "derived"
    assert any(f.startswith("region_") for f in features)


def test_pfi_rejects_unknown_feature_level(recipe_client):
    response = recipe_client.post(
        "/api/whatif/sensitivity",
        json={"workflow_id": JOB, "model_id": "rec", "method": "pfi", "feature_level": "x"},
    )
    assert response.status_code == 422


# --------------------------------------------------------------------- metrics


def test_metric_registry_exposes_mse_gini_runs_test():
    import py_yardstick
    from services.metric_registry import (
        create_metric_set_from_names,
        get_metric_info,
        normalize_metric_name,
    )

    assert normalize_metric_name("MSE") == "mse"
    assert get_metric_info("gini").minimize is False
    assert get_metric_info("runs_test").category == "diagnostic"
    rng = np.random.default_rng(1)
    truth = pd.Series(rng.normal(size=40))
    estimate = truth + rng.normal(0, 0.3, size=40)
    out = create_metric_set_from_names(["mse", "gini"])(truth, estimate)
    values = dict(zip(out["metric"], out["value"]))
    assert values["mse"] == pytest.approx(py_yardstick.mse(truth, estimate)["value"].iloc[0])
    assert values["gini"] == pytest.approx(py_yardstick.gini(truth, estimate)["value"].iloc[0])


def test_cubist_and_c5_rules_advertise_rules_support():
    """extract_rules handles both rule models, so the Rules tab must show."""
    assert {"cubist_rules", "C5_rules"} <= diag_route.RULE_MODEL_TYPES
