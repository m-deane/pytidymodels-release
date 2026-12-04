"""Diagnostics on a fit stored without its test rows.

A tuned model is refitted on the training rows and stored before it is scored,
so its ``extract_outputs()`` holds training rows only. The Curves view then
opened on the training split although the run saved test rows. The routes
score the saved test rows with the library's ``evaluate()``.
"""

from __future__ import annotations

import sys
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
from api.routes import whatif as whatif_route  # noqa: E402
from config import settings  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402
from py_yardstick import curves  # noqa: E402

JOB = "job-train-only-fit"


def _frame(n: int = 90, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": 2.0 * x1 - x2 + rng.normal(scale=0.3, size=n)})


@pytest.fixture
def stored(tmp_path, monkeypatch):
    frame = _frame()
    train, test = frame.iloc[:60].reset_index(drop=True), frame.iloc[60:].reset_index(drop=True)
    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    whatif_route._fitted_wf_cache.clear()
    joblib.dump({"lin": fit}, tmp_path / f"{JOB}_fitted.pkl")
    app = FastAPI()
    app.include_router(diag_route.router, prefix="/api/diagnostics")
    yield TestClient(app), fit, test, tmp_path
    whatif_route._fitted_wf_cache.clear()


def _post(client, path, **body):
    return client.post(path, json={"workflow_id": JOB, "model_id": "lin", **body})


def test_stored_fit_has_training_rows_only(stored):
    _, fit, _, _ = stored
    assert set(fit.extract_outputs()[0]["split"]) == {"train"}


def test_capabilities_offer_the_test_split_when_the_run_saved_test_rows(stored):
    client, _, test, tmp_path = stored
    test.to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    body = _post(client, "/api/diagnostics/capabilities").json()
    assert set(body["splits"]) == {"train", "test"}


def test_test_curves_are_the_library_curves_of_the_saved_test_rows(stored):
    client, fit, test, tmp_path = stored
    test.to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    response = _post(client, "/api/diagnostics/curves", split="test", seed=3)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["split"] == "test"
    assert body["n"] == len(test)

    scored = fit.evaluate(test, inplace=False).extract_outputs()[0]
    rows = scored[scored["split"] == "test"]
    rec = curves.rec_curve(rows["actuals"].to_numpy(), rows["fitted"].to_numpy())
    assert body["curves"]["rec"]["attrs"]["aoc"] == pytest.approx(rec.attrs["aoc"])


def test_scoring_test_rows_leaves_the_stored_fit_unchanged(stored):
    client, _, test, tmp_path = stored
    test.to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    _post(client, "/api/diagnostics/curves", split="test")
    cached = whatif_route._load_fitted_workflows(JOB)["lin"]
    assert set(cached.extract_outputs()[0]["split"]) == {"train"}


def test_no_saved_test_rows_keeps_the_training_split_only(stored):
    client, _, _, _ = stored
    body = _post(client, "/api/diagnostics/capabilities").json()
    assert body["splits"] == ["train"]
    response = _post(client, "/api/diagnostics/curves", split="test")
    assert response.status_code == 422


def test_test_rows_that_cannot_be_scored_keep_the_training_split(stored):
    client, _, test, tmp_path = stored
    test.drop(columns=["x2"]).to_parquet(tmp_path / f"{JOB}_testdata.parquet", index=False)
    body = _post(client, "/api/diagnostics/capabilities").json()
    assert body["splits"] == ["train"]
