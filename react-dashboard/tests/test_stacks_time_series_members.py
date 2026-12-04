"""``/api/stacks/ensemble`` kind=stack on a run with time-series members.

Data: ``_md/__data/refinery_margins.csv``, Algeria rows, values untouched. The
job is fitted by the executor ``/api/workflow/run`` uses (an 80% time split),
with a linear_reg (sklearn) and an arima_reg (statsmodels) workflow, so its
fitted pickle and test rows are the files the Stacking sub-tab reads.

Stacking learns the blend weights from out-of-fold member predictions. With a
time-series member those predictions must come from an expanding window of
time: every refit sees only rows that precede the rows it predicts. Shuffled
v-fold refits are never used for such a run.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "react-dashboard" / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import stacks as stacks_route  # noqa: E402
from api.routes import whatif as whatif_route  # noqa: E402
from config import settings  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

REFINERY = REPO / "_md" / "__data" / "refinery_margins.csv"
PREDICTORS = ["brent", "dubai", "wti", "brent_cracking_nw_europe"]
FORMULA = "refinery_kbd ~ " + " + ".join(PREDICTORS)
LINEAR = {
    "name": "Linear Regression",
    "model_type": "linear_reg",
    "engine": "sklearn",
    "params": {},
}
ARIMA = {
    "name": "ARIMA",
    "model_type": "arima_reg",
    "engine": "statsmodels",
    "params": {"non_seasonal_ar": 1, "non_seasonal_differences": 0, "non_seasonal_ma": 0},
}
FOREST = {
    "name": "Random Forest",
    "model_type": "rand_forest",
    "engine": "sklearn",
    "params": {"trees": 25},
}
TS_JOB = "3f6b1c2e-8a4d-4e7f-9b0c-5d2a7e1f4c93"
TABULAR_JOB = "7c2e9a41-5b3d-4f8e-a6c1-0e9d3b7f2a58"
TS_MEMBERS = ["formula_1_linear_reg", "formula_1_arima_reg"]
V = 5


def _config(models):
    return {
        "column_roles": {"target": "refinery_kbd", "date": "date", "predictors": PREDICTORS},
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": FORMULA, "steps": []}],
        "models": models,
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": True},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "rsq"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    """Results dir holding a linear_reg + arima_reg job and a tabular job."""
    upload_dir = tmp_path_factory.mktemp("uploads")
    results_dir = tmp_path_factory.mktemp("results")
    refinery = pd.read_csv(REFINERY)
    algeria = refinery[refinery["country"] == "Algeria"].drop(columns=["country"])
    data_path = upload_dir / "refinery_algeria.csv"
    algeria.to_csv(data_path, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_workflow_sync(str(data_path), _config([LINEAR, ARIMA]), results_dir, TS_JOB)
        execute_workflow_sync(str(data_path), _config([LINEAR, FOREST]), results_dir, TABULAR_JOB)
    assert (results_dir / f"{TS_JOB}_fitted.pkl").exists()
    assert (results_dir / f"{TS_JOB}_testdata.parquet").exists()
    return results_dir


@pytest.fixture
def client(jobs, monkeypatch):
    monkeypatch.setattr(settings, "RESULTS_DIR", jobs)
    whatif_route._fitted_wf_cache.clear()
    app = FastAPI()
    app.include_router(stacks_route.router, prefix="/api/stacks")
    yield TestClient(app)
    whatif_route._fitted_wf_cache.clear()


def _stack(client, job, members, **body):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return client.post(
            "/api/stacks/ensemble",
            json={"workflow_id": job, "model_ids": members, "kind": "stack", "v": V, **body},
        )


def _train_rows(job):
    fits = whatif_route._load_fitted_workflows(job)
    first = next(iter(fits.values()))
    return fits, whatif_route._get_training_data(first)


def test_stack_with_an_arima_member_blends_and_reports_weights(client):
    response = _stack(client, TS_JOB, TS_MEMBERS)
    assert response.status_code == 200, response.text
    body = response.json()

    weights = {row["model"]: row["weight"] for row in body["weights"]}
    assert set(TS_MEMBERS) <= set(weights), weights
    assert all(np.isfinite(weights[m]) for m in TS_MEMBERS)
    assert sum(weights[m] for m in TS_MEMBERS) > 0

    assert {m["model"] for m in body["member_metrics"]} == set(TS_MEMBERS)
    assert body["eval_split"] == "test"
    assert np.isfinite(body["ensemble_metrics"]["rmse"])
    assert len(body["predictions"]) == body["ensemble_metrics"]["n"] > 0

    _, train = _train_rows(TS_JOB)
    blocks = np.array_split(np.arange(len(train)), V + 1)
    assert body["out_of_fold"] == {
        "scheme": "expanding_window",
        "v": V,
        "n_rows": len(train) - len(blocks[0]),
        "n_train": len(train),
    }


def test_time_series_stack_refits_only_on_rows_before_the_rows_it_predicts(client, monkeypatch):
    """No shuffled v-fold, and every refit's rows end before its predictions start."""
    import py_rsample
    from py_workflows.workflow import Workflow

    def no_vfold(*args, **kwargs):
        raise AssertionError("shuffled v-fold must not be used for a time-series stack")

    monkeypatch.setattr(py_rsample, "vfold_cv", no_vfold)

    fits, train = _train_rows(TS_JOB)
    fitted_on = []
    real_fit = Workflow.fit

    def recording_fit(self, data, *args, **kwargs):
        fitted_on.append(pd.to_datetime(data["date"]))
        return real_fit(self, data, *args, **kwargs)

    monkeypatch.setattr(Workflow, "fit", recording_fit)
    response = _stack(client, TS_JOB, TS_MEMBERS)
    assert response.status_code == 200, response.text

    dates = pd.to_datetime(train["date"]).reset_index(drop=True)
    assert dates.is_monotonic_increasing
    blocks = np.array_split(np.arange(len(train)), V + 1)
    # One refit per member per fold, each on the rows up to the fold's block.
    assert len(fitted_on) == len(TS_MEMBERS) * V
    for member in range(len(TS_MEMBERS)):
        for k in range(1, V + 1):
            seen = fitted_on[member * V + (k - 1)]
            assert len(seen) == sum(len(b) for b in blocks[:k])
            assert seen.is_monotonic_increasing
            assert seen.max() < dates.iloc[blocks[k]].min()
            assert seen.max() == dates.iloc[blocks[k - 1]].max()


def test_time_series_stack_weights_match_the_library_on_expanding_folds(client):
    from py_stacks import stacks as make_stack

    response = _stack(client, TS_JOB, TS_MEMBERS, penalty=0.01, mixture=1.0, non_negative=True)
    assert response.status_code == 200, response.text
    got = {row["model"]: row["weight"] for row in response.json()["weights"]}

    fits, train = _train_rows(TS_JOB)
    train = train.reset_index(drop=True)
    blocks = np.array_split(np.arange(len(train)), V + 1)
    stack = make_stack()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in TS_MEMBERS:
            parts = []
            for k in range(1, V + 1):
                analysis = train.iloc[np.concatenate(blocks[:k])].reset_index(drop=True)
                assessment = train.iloc[blocks[k]].reset_index(drop=True)
                pred = fits[name].workflow.fit(analysis).predict(assessment)
                parts.append(
                    pd.DataFrame(
                        {
                            ".pred": pred[".pred"].to_numpy(dtype=float),
                            ".fold": k - 1,
                            "actual": assessment["refinery_kbd"].to_numpy(dtype=float),
                        }
                    )
                )
            stack = stack.add_candidates(
                pd.concat(parts).reset_index(drop=True), name=name, fitted_models={name: fits[name]}
            )
        expected = stack.blend_predictions(penalty=0.01, mixture=1.0, non_negative=True)
    want = {
        row["model"]: row["weight"]
        for row in expected.get_model_weights().to_dict(orient="records")
    }
    assert set(got) == set(want)
    for model, weight in want.items():
        assert got[model] == pytest.approx(weight, rel=1e-9, abs=1e-12), model


def test_time_ordered_rows_sorts_by_the_date_column():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-03-01", "2020-01-01", "2020-02-01", "2020-01-01"]),
            "y": [3.0, 1.0, 2.0, 1.5],
        }
    )
    ordered = stacks_route._time_ordered_rows(frame)
    assert ordered["date"].is_monotonic_increasing
    assert list(ordered.index) == [0, 1, 2, 3]
    # A stable sort: rows that share a date keep their stored order.
    assert ordered["y"].tolist() == [1.0, 1.5, 2.0, 3.0]

    in_order = frame.sort_values("date", kind="stable").reset_index(drop=True)
    pd.testing.assert_frame_equal(stacks_route._time_ordered_rows(in_order), in_order)


def test_too_many_folds_for_the_training_rows_is_a_400(client):
    _, train = _train_rows(TS_JOB)
    response = client.post(
        "/api/stacks/ensemble",
        json={
            "workflow_id": TS_JOB,
            "model_ids": TS_MEMBERS,
            "kind": "stack",
            "v": len(train),
        },
    )
    assert response.status_code == 400, response.text
    assert "expanding-window" in response.json()["detail"]


def test_tabular_members_keep_shuffled_vfold(client):
    response = _stack(client, TABULAR_JOB, ["formula_1_linear_reg", "formula_1_rand_forest"])
    assert response.status_code == 200, response.text
    body = response.json()
    _, train = _train_rows(TABULAR_JOB)
    assert body["out_of_fold"] == {
        "scheme": "vfold",
        "v": V,
        "n_rows": len(train),
        "n_train": len(train),
    }
