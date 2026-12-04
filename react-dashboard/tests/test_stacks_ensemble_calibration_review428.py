"""Review 428: ``/stacks/ensemble`` kind=simple interval calibration.

The route used to calibrate the ``SimpleEnsemble`` intervals on the members'
own training rows (in-sample residuals). With a random-forest member those
residuals are close to training error and the 95% interval under-covered
(92.75% on held-out rows). Intervals must now come from out-of-fold ensemble
residuals of the training rows.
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

from api.routes import stacks as stacks_route  # noqa: E402
from api.routes import whatif as whatif_route  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import linear_reg, rand_forest  # noqa: E402
from py_workflows import workflow  # noqa: E402

JOB = "calib428_job"


def _data():
    rng = np.random.default_rng(3)
    n = 1200
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["y"] = 2 * d.x1 + np.sin(3 * d.x2) + rng.normal(size=n)
    return d.iloc[:400].reset_index(drop=True), d.iloc[400:].reset_index(drop=True)


@pytest.fixture(scope="module")
def setup():
    train, test = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fit_members(train), train, test


def _fit_members(train):
    rf = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(rand_forest(trees=200).set_mode("regression"))
        .fit(train)
    )
    lm = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    return {"rf": rf, "lm": lm}


@pytest.fixture
def client(setup, tmp_path, monkeypatch):
    fits, _, test = setup
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    joblib.dump(fits, tmp_path / f"{JOB}_fitted.pkl")
    test.to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    app = FastAPI()
    app.include_router(stacks_route.router, prefix="/api/stacks")
    yield TestClient(app)
    whatif_route._fitted_wf_cache.clear()


def _post(client, **body):
    response = client.post(
        "/api/stacks/ensemble",
        json={"workflow_id": JOB, "model_ids": ["rf", "lm"], "kind": "simple", **body},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _conformal(residuals, alpha):
    abs_r = np.sort(np.abs(residuals[np.isfinite(residuals)]))
    k = int(np.ceil((len(abs_r) + 1) * (1 - alpha)))
    return abs_r[min(k, len(abs_r)) - 1]


def test_simple_ensemble_half_width_is_out_of_fold(client, setup):
    from py_rsample import vfold_cv
    from py_stacks import SimpleEnsemble

    fits, train, test = setup
    body = _post(client, alpha=0.05, v=5)
    assert body["interval"]["calibration"] == "out_of_fold_vfold"
    assert body["interval"]["n_calibration"] == len(train)

    # Independent out-of-fold computation with the same seeded folds.
    frame = pd.DataFrame({"_row": np.arange(len(train))})
    residuals = []
    for split in vfold_cv(frame, v=5, seed=42).splits:
        a = train.iloc[split.analysis()["_row"].to_numpy()].reset_index(drop=True)
        b = train.iloc[split.assessment()["_row"].to_numpy()].reset_index(drop=True)
        members = {k: fits[k].workflow.fit(a) for k in ("rf", "lm")}
        pred = SimpleEnsemble(models=members).predict(b)[".pred"].to_numpy()
        residuals.append(b["y"].to_numpy() - pred)
    expected = _conformal(np.concatenate(residuals), 0.05)
    assert body["interval"]["mean_width"] == pytest.approx(2 * expected, rel=1e-9)

    # The old in-sample calibration is strictly narrower.
    in_sample = SimpleEnsemble(models=fits).calibrate(train, outcome="y")
    old_width = np.mean(
        np.diff(
            in_sample.predict(test, type="pred_int", alpha=0.05)[
                [".pred_lower", ".pred_upper"]
            ].to_numpy(),
            axis=1,
        )
    )
    assert body["interval"]["mean_width"] > old_width * 1.05

    # Point predictions still come from the full fits.
    direct = SimpleEnsemble(models=fits).predict(test)[".pred"].to_numpy()
    assert [p[".pred"] for p in body["predictions"]] == pytest.approx(direct.tolist())


def test_simple_ensemble_held_out_coverage_near_nominal(client):
    body = _post(client, alpha=0.05, v=5)
    # In-sample calibration gave 0.9275 on these 800 held-out rows.
    assert body["interval"]["coverage"] >= 0.94


@pytest.mark.parametrize("body", [{"alpha": 0.0}, {"alpha": 1.0}, {"v": 1}])
def test_simple_ensemble_rejects_bad_alpha_and_v(client, body):
    response = client.post(
        "/api/stacks/ensemble",
        json={"workflow_id": JOB, "model_ids": ["rf", "lm"], "kind": "simple", **body},
    )
    assert response.status_code == 400, response.text


def test_simple_ensemble_time_series_member_uses_expanding_window(tmp_path, monkeypatch):
    """A time-series member switches calibration to expanding-window blocks.

    With v=4 the 250 training rows split into 5 chronological blocks; the
    first is only ever training, so 200 residuals calibrate the interval.
    """
    from py_parsnip import arima_reg

    rng = np.random.default_rng(0)
    n = 310
    d = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=n, freq="D"), "x1": rng.normal(size=n)}
    )
    d["y"] = np.cumsum(rng.normal(size=n)) * 0.3 + d.x1 + 10
    train, test = d.iloc[:250].reset_index(drop=True), d.iloc[250:].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {
            "ar": workflow()
            .add_formula("y ~ date")
            .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0))
            .fit(train),
            "lm": workflow().add_formula("y ~ x1").add_model(linear_reg()).fit(train),
        }
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    joblib.dump(fits, tmp_path / "ts428_fitted.pkl")
    test.to_parquet(tmp_path / "ts428_testdata.parquet", index=False)
    app = FastAPI()
    app.include_router(stacks_route.router, prefix="/api/stacks")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            response = TestClient(app).post(
                "/api/stacks/ensemble",
                json={"workflow_id": "ts428", "model_ids": ["ar", "lm"], "kind": "simple", "v": 4},
            )
    finally:
        whatif_route._fitted_wf_cache.clear()
    assert response.status_code == 200, response.text
    interval = response.json()["interval"]
    assert interval["calibration"] == "out_of_fold_expanding"
    assert interval["n_calibration"] == 200
    assert interval["mean_width"] > 0


def test_calibration_splits_reject_v_above_rows():
    """v larger than the row count is refused before any fold arrays are built."""
    from fastapi import HTTPException

    for time_ordered, too_big in ((True, 10), (False, 11), (True, 10**9)):
        with pytest.raises(HTTPException) as exc:
            stacks_route._calibration_splits(10, too_big, time_ordered)
        assert exc.value.status_code == 400
        assert "too large" in exc.value.detail
    assert len(stacks_route._calibration_splits(10, 9, True)) == 9
    assert len(stacks_route._calibration_splits(10, 10, False)) == 10


def test_simple_ensemble_rejects_v_above_training_rows(client):
    response = client.post(
        "/api/stacks/ensemble",
        json={"workflow_id": JOB, "model_ids": ["rf", "lm"], "kind": "simple", "v": 10**9},
    )
    assert response.status_code == 400, response.text
    assert "too large" in response.json()["detail"]
