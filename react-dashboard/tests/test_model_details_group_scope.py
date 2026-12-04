"""Model Details for one group of a grouped run.

The selector offers a group of three kinds of run, and the diagnostics,
importance and relationship (PDP / ICE / ALE) routes must serve each:

- a nested run: the group has its own fit, persisted as ``<wflow>__<group>``
  while the results label the model ``"<wflow> | <model type>"``;
- a global fit, and a standard fit on panel data: one model for every group
  (a pooled fit), so the group's rows of that model are used and the response
  says so (``pooled`` / ``pooled_scope``).

Real fits on the Algeria, Denmark and Italy rows of
``_md/__data/refinery_margins.csv`` are persisted with joblib where the
executor writes them. Every number is compared with a direct library call.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import diagnostics as diag_route  # noqa: E402
from api.routes import results as results_route  # noqa: E402
from api.routes import whatif as whatif_route  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import decision_tree, influence_outliers, linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from py_yardstick import curves  # noqa: E402

PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
OUTCOME = "refinery_kbd"
FORMULA = f"{OUTCOME} ~ " + " + ".join(PREDICTORS)
COUNTRIES = ["Algeria", "Denmark", "Italy"]
LIN = "formula_1_linear_reg"
TREE = "formula_1_decision_tree"
JOBS = {"global": "grp_global", "panel": "grp_panel", "nested": "grp_nested"}
POOLED_MODES = ["global", "panel"]


@pytest.fixture(scope="module")
def panel():
    """(train, test): the three countries' rows, split at one date."""
    frame = pd.read_csv(REPO / "_md" / "__data" / "refinery_margins.csv", parse_dates=["date"])
    frame = frame[frame["country"].isin(COUNTRIES)][["date", "country", OUTCOME, *PREDICTORS]]
    frame = frame.sort_values(["date", "country"]).reset_index(drop=True)
    dates = np.sort(frame["date"].unique())
    cutoff = dates[int(len(dates) * 0.8)]
    train = frame[frame["date"] < cutoff].reset_index(drop=True)
    test = frame[frame["date"] >= cutoff].reset_index(drop=True)
    return train, test


@pytest.fixture(scope="module")
def fits(panel):
    """Fitted workflows per run kind, keyed as the executor persists them."""
    train, test = panel
    warnings.simplefilter("ignore")
    specs = {
        LIN: workflow().add_formula(FORMULA).add_model(linear_reg()),
        TREE: workflow()
        .add_formula(FORMULA)
        .add_model(decision_tree(tree_depth=3).set_mode("regression")),
    }
    stored = {
        "global": {key: wf.fit_global(train, group_col="country") for key, wf in specs.items()},
        "panel": {key: wf.fit(train) for key, wf in specs.items()},
        "nested": {},
    }
    for key, wf in specs.items():
        nested = wf.fit_nested(train, group_col="country").evaluate(test)
        for group, group_fit in nested.group_fits.items():
            stored["nested"][f"{key}__{group}"] = group_fit
        stored["nested"][key] = next(iter(nested.group_fits.values()))
    return stored


@pytest.fixture
def client(fits, panel, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    for mode, job in JOBS.items():
        results_route._results_cache.pop(job, None)
        joblib.dump(fits[mode], tmp_path / f"{job}_fitted.pkl")
        panel[1].to_parquet(tmp_path / f"{job}_testdata.parquet", index=False)
        stored = {
            "metadata": {
                "fit_mode": "standard" if mode == "panel" else mode,
                "group_column": "country",
            },
            "outputs": [],
            "coefficients": [],
            "stats": [],
        }
        (tmp_path / f"{job}.json").write_text(json.dumps(stored))
    app = FastAPI()
    app.include_router(diag_route.router, prefix="/api/diagnostics")
    app.include_router(whatif_route.router, prefix="/api/whatif")
    app.include_router(results_route.router, prefix="/api/results")
    yield TestClient(app)
    whatif_route._fitted_wf_cache.clear()
    for job in JOBS.values():
        results_route._results_cache.pop(job, None)


def _diag(client, route, mode, **body):
    return client.post(f"/api/diagnostics/{route}", json={"workflow_id": JOBS[mode], **body})


def _pdp(client, mode, model_id, **params):
    return client.get(f"/api/results/{JOBS[mode]}/pdp/{quote(model_id)}", params=params)


def _group_outputs(fit, train: pd.DataFrame, group: str) -> pd.DataFrame:
    """The pooled fit's training rows of one group, from the library."""
    outputs = fit.extract_outputs()[0].reset_index(drop=True)
    assert len(outputs) == len(train)
    return outputs[(train["country"] == group).to_numpy()]


# ------------------------------------------------------------ fit selection


def test_results_model_id_of_a_nested_run_selects_the_group_fit(fits):
    key, fit = whatif_route._select_workflow(fits["nested"], f"{LIN} | linear_reg", "Italy")
    assert key == f"{LIN}__Italy"
    assert fit is fits["nested"][f"{LIN}__Italy"]


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_group_of_a_pooled_fit_selects_that_fit(fits, mode):
    key, fit = whatif_route._select_workflow(fits[mode], LIN, "Denmark")
    assert key == LIN
    assert fit is fits[mode][LIN]


@pytest.mark.parametrize("mode", ["global", "panel", "nested"])
def test_a_group_the_run_does_not_have_is_404(fits, mode):
    with pytest.raises(HTTPException) as err:
        whatif_route._select_workflow(fits[mode], LIN, "Atlantis")
    assert err.value.status_code == 404
    assert "Atlantis" in err.value.detail


def test_a_single_series_fit_has_no_group_to_select(panel):
    train = panel[0]
    series = train[train["country"] == "Denmark"].drop(columns=["country"])
    fit = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(series)
    with pytest.raises(HTTPException) as err:
        whatif_route._select_workflow({LIN: fit}, LIN, "Denmark")
    assert err.value.status_code == 404
    assert "not a grouped/nested workflow" in err.value.detail


# -------------------------------------------------------------- diagnostics


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_pooled_group_capabilities_and_influence_are_that_groups_rows(client, fits, panel, mode):
    train = panel[0]
    whole = _diag(client, "influence", mode, model_id=LIN).json()
    assert whole["pooled"] is False and whole["n"] == len(train)

    flagged_total = 0
    for group in COUNTRIES:
        caps = _diag(client, "capabilities", mode, model_id=LIN, group_val=group)
        assert caps.status_code == 200, caps.text
        assert caps.json()["pooled"] is True and caps.json()["pooled_scope"] == "group"
        assert caps.json()["has_influence"] is True

        response = _diag(client, "influence", mode, model_id=LIN, group_val=group)
        assert response.status_code == 200, response.text
        body = response.json()
        expected = _group_outputs(fits[mode][LIN], train, group)
        assert body["model_id"] == LIN
        assert body["pooled"] is True and body["pooled_scope"] == "group"
        assert body["n"] == len(expected) == int((train["country"] == group).sum())
        assert [p["actuals"] for p in body["points"]] == pytest.approx(expected["actuals"].tolist())
        assert [p["cooks_d"] for p in body["points"]] == pytest.approx(expected["cooks_d"].tolist())
        assert sum(p["flagged"] for p in body["points"]) == body["n_flagged"]
        flagged_total += body["n_flagged"]
    # The groups partition the pooled model's flagged rows.
    assert flagged_total == whole["n_flagged"] == len(influence_outliers(fits[mode][LIN]))


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_pooled_group_curves_use_that_groups_rows(client, fits, panel, mode):
    train = panel[0]
    response = _diag(client, "curves", mode, model_id=LIN, group_val="Denmark", split="train")
    assert response.status_code == 200, response.text
    body = response.json()
    expected = _group_outputs(fits[mode][LIN], train, "Denmark")
    assert body["pooled"] is True and body["pooled_scope"] == "group"
    assert body["n"] == len(expected)
    direct = curves.rec_curve(expected["actuals"].to_numpy(), expected["fitted"].to_numpy())
    assert body["curves"]["rec"]["attrs"]["aoc"] == pytest.approx(direct.attrs["aoc"])
    whole = _diag(client, "curves", mode, model_id=LIN, split="train").json()
    assert whole["n"] == len(train) and whole["pooled"] is False


def test_panel_fit_test_rows_scored_on_request_stay_with_their_group(client, panel):
    """A standard fit on panel data is stored without test rows; the rows the
    diagnostics score from the saved test frame are still narrowed to the group."""
    test = panel[1]
    caps = _diag(client, "capabilities", "panel", model_id=LIN, group_val="Denmark").json()
    assert caps["pooled_scope"] == "group" and "test" in caps["splits"]
    body = _diag(client, "curves", "panel", model_id=LIN, group_val="Denmark", split="test").json()
    assert body["pooled"] is True and body["pooled_scope"] == "group"
    assert body["n"] == int((test["country"] == "Denmark").sum()) > 0
    whole = _diag(client, "curves", "panel", model_id=LIN, split="test").json()
    assert whole["n"] == len(test)


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_pooled_group_rules_are_the_pooled_models_rules(client, mode):
    whole = _diag(client, "rules", mode, model_id=TREE).json()
    response = _diag(client, "rules", mode, model_id=TREE, group_val="Denmark")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["pooled"] is True and whole["pooled"] is False
    assert body["n_rules"] == whole["n_rules"] > 0
    assert body["rules"] == whole["rules"]


def test_nested_group_diagnostics_use_the_groups_own_fit(client, fits, panel):
    train, test = panel
    model_id = f"{LIN} | linear_reg"
    own = fits["nested"][f"{LIN}__Italy"]

    caps = _diag(client, "capabilities", "nested", model_id=model_id, group_val="Italy")
    assert caps.status_code == 200, caps.text
    assert caps.json()["model_id"] == f"{LIN}__Italy"
    assert caps.json()["pooled"] is False
    assert set(caps.json()["splits"]) == {"train", "test"}

    influence = _diag(client, "influence", "nested", model_id=model_id, group_val="Italy").json()
    assert influence["n"] == int((train["country"] == "Italy").sum())
    assert influence["n_flagged"] == len(influence_outliers(own))
    assert influence["pooled"] is False

    scored = _diag(client, "curves", "nested", model_id=model_id, group_val="Italy", split="test")
    assert scored.json()["n"] == int((test["country"] == "Italy").sum())

    rules = _diag(client, "rules", "nested", model_id=f"{TREE} | decision_tree", group_val="Italy")
    assert rules.status_code == 200, rules.text
    assert rules.json()["model_id"] == f"{TREE}__Italy" and rules.json()["pooled"] is False


# --------------------------------------------------------------- importance


def _pfi(client, mode, **body):
    payload = {"workflow_id": JOBS[mode], "method": "pfi", "feature_level": "original", **body}
    return client.post("/api/whatif/sensitivity", json=payload)


def _scores(frame) -> dict:
    return {str(row.feature): float(row.importance) for row in frame.itertuples(index=False)}


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_pooled_group_importance_is_scored_on_that_groups_rows(client, fits, panel, mode):
    train = panel[0]
    response = _pfi(client, mode, model_id=LIN, group_val="Denmark")
    assert response.status_code == 200, response.text
    served = {row["feature"]: row["importance"] for row in response.json()["scores"]}

    rows = train[train["country"] == "Denmark"].copy()
    # Every level stays known, as the global fit's group dummy needs.
    rows["country"] = pd.Categorical(rows["country"], categories=sorted(COUNTRIES))
    direct = fits[mode][LIN].sensitivity(
        rows,
        method="pfi",
        feature_level="original",
        sample_size=min(200, len(rows)),
    )
    assert served == pytest.approx(_scores(direct.scores))
    if mode == "global":
        # The group column cannot vary inside one group.
        assert served["country"] == pytest.approx(0.0)

    whole = {
        row["feature"]: row["importance"]
        for row in _pfi(client, mode, model_id=LIN).json()["scores"]
    }
    assert whole["brent"] != pytest.approx(served["brent"])


def test_nested_group_importance_uses_the_groups_own_fit(client):
    response = _pfi(client, "nested", model_id=f"{LIN} | linear_reg", group_val="Italy")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == f"{LIN}__Italy" and body["group_val"] == "Italy"
    assert {row["feature"] for row in body["scores"]} == set(PREDICTORS)


# ----------------------------------------------------- PDP / ICE / ALE rows


def _mean_prediction(fit, rows: pd.DataFrame, variable: str, value: float) -> float:
    return float(fit.predict(rows.assign(**{variable: value}))[".pred"].mean())


@pytest.mark.parametrize("mode", POOLED_MODES)
def test_pdp_of_a_pooled_group_is_the_pooled_fit_on_that_groups_test_rows(
    client, fits, panel, mode
):
    test = panel[1]
    whole = _pdp(client, mode, LIN, variable="brent").json()
    assert whole["pooled"] is True and whole["pooled_scope"] == "all_groups"
    assert whole["group"] is None

    response = _pdp(client, mode, LIN, variable="brent", group="Denmark", plot_type="ICE")
    assert response.status_code == 200, response.text
    body = response.json()
    rows = test[test["country"] == "Denmark"]
    fit = fits[mode][LIN]
    assert body["method"] == "model_pdp" and body["approximation"] is False
    assert body["group"] == "Denmark"
    assert body["pooled"] is True and body["pooled_scope"] == "group"
    assert body["x_values"][0] == pytest.approx(float(rows["brent"].quantile(0.02)))
    for i in (0, -1):
        expected = _mean_prediction(fit, rows, "brent", body["x_values"][i])
        assert body["y_values"][i] == pytest.approx(expected)
    # ICE instances are Denmark's rows only.
    assert len(body["ice_lines"]) == min(20, len(rows))
    first = fit.predict(rows.assign(brent=body["x_values"][0]))[".pred"].iloc[0]
    assert body["ice_lines"][0][0] == pytest.approx(float(first))
    assert body["y_values"] != pytest.approx(whole["y_values"])

    ale = _pdp(client, mode, LIN, variable="brent", group="Denmark", plot_type="ALE").json()
    assert ale["method"] == "model_ale" and ale["pooled_scope"] == "group"


def test_pdp_of_a_nested_group_is_that_groups_own_fit(client, fits, panel):
    test = panel[1]
    model_id = f"{LIN} | linear_reg"
    response = _pdp(client, "nested", model_id, variable="brent", group="Italy", plot_type="ICE")
    assert response.status_code == 200, response.text
    body = response.json()
    rows = test[test["country"] == "Italy"]
    own = fits["nested"][f"{LIN}__Italy"]
    assert body["method"] == "model_pdp" and body["approximation"] is False
    assert body["group"] == "Italy" and body["pooled"] is False
    assert body["y_values"][0] == pytest.approx(
        _mean_prediction(own, rows, "brent", body["x_values"][0])
    )
    assert len(body["ice_lines"]) == min(20, len(rows))

    other = _pdp(client, "nested", model_id, variable="brent", group="Algeria").json()
    assert other["y_values"] != pytest.approx(body["y_values"])

    tree = _pdp(client, "nested", f"{TREE} | decision_tree", variable="brent", group="Italy")
    assert tree.status_code == 200, tree.text
    assert tree.json()["method"] == "model_pdp"


@pytest.mark.parametrize("mode", ["global", "panel", "nested"])
def test_pdp_of_a_group_the_run_does_not_have_is_404(client, mode):
    model_id = f"{LIN} | linear_reg" if mode == "nested" else LIN
    response = _pdp(client, mode, model_id, variable="brent", group="Atlantis")
    assert response.status_code == 404
    assert "Atlantis" in response.json()["detail"]
