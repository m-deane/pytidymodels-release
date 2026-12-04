"""Every formula /api/formula/generate returns is one /api/workflow/run accepts.

The generator used to write interactions as ``I(a*b)`` and polynomials as
``I(a**n)``. ``/api/formula/validate`` and ``/api/workflow/run`` refuse any
``I()`` (the strict ``py_hardhat.formula_safety.validate_formula``), so a
generated formula failed on Run. Interactions now come back as ``a:b``;
polynomial terms, which the strict check accepts in no form, are a 400.

The real app runs here, the strict checker is the library's own, and the
generated interaction formula is fitted through ``/api/workflow/run``.
"""

from __future__ import annotations

import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

import api.routes.workflow as workflow_routes  # noqa: E402
from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402
from py_hardhat.formula_safety import validate_formula as strict_validate  # noqa: E402
from py_parsnip import linear_reg  # noqa: E402
from py_workflowsets.formula_generator import (  # noqa: E402
    generate_formula_combinations,
    leave_out_formula_vars,
)

PREDICTORS = ["x1", "x2", "x3"]
COLUMNS = ["y", *PREDICTORS]
FILE_ID = "3f9c1d2e-0001-4a5b-8c7d-9e0f1a2b3c01"

MODES = {
    "combination": {"predictors": PREDICTORS, "min_predictors": 1},
    "leave_out": {"predictors": PREDICTORS},
    "positional": {"predictor_positions": {"1": ["x1", "x2"], "2": ["x3"]}},
}


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.uniform(1, 5, n)
    x3 = rng.normal(2, 1, n)
    y = 1.5 * x1 - 0.7 * x2 + 0.4 * x3 + 2.0 * x1 * x2 + rng.normal(0, 0.3, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-03", periods=n, freq="W"),
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "y": y,
        }
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(settings, name, folder)
    monkeypatch.setattr(workflow_routes, "_jobs", OrderedDict())
    monkeypatch.setattr(workflow_routes, "_JOBS_FILE", settings.RESULTS_DIR / "_jobs.json")
    before = set(data_routes._data_cache)
    from main import app

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _generate(client, mode: str, **options):
    body = {"outcome": "y", "mode": mode, **MODES[mode], **options}
    return client.post("/api/formula/generate", json=body)


def _library_formulas(mode: str, **options) -> list:
    """What py_workflowsets itself generates for the same request."""
    if mode == "leave_out":
        return leave_out_formula_vars(outcome="y", predictors=PREDICTORS, **options)
    if mode == "positional":
        return generate_formula_combinations(
            outcome="y", predictor_positions={1: ["x1", "x2"], 2: ["x3"]}, **options
        )
    return generate_formula_combinations(
        outcome="y", predictors=PREDICTORS, min_predictors=1, **options
    )


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("interactions", [False, True])
def test_every_generated_formula_passes_the_run_check_and_validate(client, mode, interactions):
    response = _generate(client, mode, include_interactions=interactions)

    assert response.status_code == 200, response.text
    body = response.json()
    formulas = body["formulas"]
    assert body["count"] == len(formulas) > 0
    for formula in formulas:
        assert "I(" not in formula
        strict_validate(formula, COLUMNS)  # raises ValueError when the run route would refuse
        checked = client.post(
            "/api/formula/validate", json={"formula": formula, "columns": COLUMNS}
        ).json()
        assert checked["valid"] is True, (formula, checked["errors"])


@pytest.mark.parametrize("mode", sorted(MODES))
def test_interactions_are_the_library_ones_written_with_a_colon(client, mode):
    library = _library_formulas(mode, include_interactions=True)
    with_i = [f for f in library if "I(" in f]
    assert with_i, "the library no longer writes I(a*b); this test needs revisiting"

    formulas = _generate(client, mode, include_interactions=True).json()["formulas"]

    # Same formulas, same order, one for one; only the spelling of the product differs.
    assert len(formulas) == len(library)
    for ours, theirs in zip(formulas, library):
        if "I(" not in theirs:
            assert ours == theirs
            continue
        assert ":" in ours
        assert ours.replace(":", "*").split(" + ") == [
            term[2:-1] if term.startswith("I(") else term for term in theirs.split(" + ")
        ]
    assert sum(":" in f for f in formulas) == len(with_i)


def test_the_colon_interaction_fits_the_same_model_as_the_i_form():
    data = _frame()
    train, test = data.iloc[:90], data.iloc[90:]
    generated = linear_reg().fit(train, "y ~ x1 + x2 + x1:x2").predict(test)[".pred"]
    original = linear_reg().fit(train, "y ~ x1 + x2 + I(x1*x2)").predict(test)[".pred"]
    np.testing.assert_allclose(generated.to_numpy(), original.to_numpy(), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mode", sorted(MODES))
@pytest.mark.parametrize("degree", [2, 3])
def test_polynomial_terms_are_refused_with_the_reason(client, mode, degree):
    # The library would return I(x**n) formulas here, and the run check refuses them.
    library = _library_formulas(mode, include_polynomials=True, polynomial_degree=degree)
    refused = [f for f in library if f"**{degree})" in f]
    assert refused
    for formula in refused:
        with pytest.raises(ValueError, match=r"I\(\)"):
            strict_validate(formula, COLUMNS)

    response = _generate(client, mode, include_polynomials=True, polynomial_degree=degree)

    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "cannot be run by the dashboard" in detail
    assert "include_polynomials" in detail
    assert "step_poly" in detail


def test_polynomials_are_refused_even_with_interactions_on(client):
    response = _generate(client, "combination", include_interactions=True, include_polynomials=True)
    assert response.status_code == 400
    assert "Polynomial terms cannot be run by the dashboard" in response.json()["detail"]


def test_a_column_name_no_runnable_formula_can_hold_is_a_400(client):
    response = client.post(
        "/api/formula/generate",
        json={"outcome": "y", "mode": "combination", "predictors": ["x1", "unit price"]},
    )
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "cannot be run by the dashboard" in detail
    assert "unit" in detail


@pytest.mark.parametrize("mode", sorted(MODES))
def test_a_request_without_its_predictors_is_a_400_not_a_500(client, mode):
    response = client.post("/api/formula/generate", json={"outcome": "y", "mode": mode})
    assert response.status_code == 400, response.text
    assert "is required" in response.json()["detail"]


def test_a_generated_interaction_formula_runs_through_the_workflow_route(client):
    _frame().to_csv(settings.UPLOAD_DIR / f"{FILE_ID}.csv", index=False)
    formulas = _generate(client, "combination", include_interactions=True).json()["formulas"]
    formula = next(f for f in formulas if f == "y ~ x1 + x2 + x1:x2")

    submitted = client.post(
        "/api/workflow/run",
        json={
            "data_file_id": FILE_ID,
            "column_roles": {"target": "y", "date": "date", "predictors": PREDICTORS},
            "split_config": {"type": "initial_time_split", "prop": 0.8},
            "recipes": [{"name": "generated", "formula": formula, "steps": []}],
            "models": [
                {
                    "name": "Linear Regression",
                    "model_type": "linear_reg",
                    "engine": "sklearn",
                    "params": {},
                }
            ],
            "workflow_set": {"mode": "cross", "fit_mode": "standard"},
            "tuning": {"method": "none"},
            "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
            "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
            "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        },
    )
    assert submitted.status_code == 200, submitted.text
    job_id = submitted.json()["job_id"]

    deadline = time.time() + 240
    status = client.get(f"/api/workflow/status/{job_id}").json()
    while status["status"] in ("pending", "running") and time.time() < deadline:
        time.sleep(0.2)
        status = client.get(f"/api/workflow/status/{job_id}").json()
    assert status["status"] == "completed", status

    results = client.get(f"/api/results/{job_id}").json()
    assert results.get("workflow_errors", []) == []
    variables = {row["variable"] for row in results["coefficients"]}
    assert "x1:x2" in variables, variables
    test_rmse = [
        row["value"]
        for row in results["stats"]
        if row.get("split") == "test" and row.get("metric") == "rmse"
    ]
    # The data has a strong x1*x2 effect (coefficient 2.0, noise sd 0.3).
    assert len(test_rmse) == 1 and 0 < test_rmse[0] < 0.6, test_rmse
