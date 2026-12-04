"""/api/formula/validate and the served templates agree with /api/workflow/run.

The run route refuses a recipe formula that the strict
``py_hardhat.formula_safety.validate_formula`` refuses (any ``I()``, an unknown
name, attribute access, ...). The formula route used to mark ``I()`` formulas
valid and to serve two ``I()`` templates, so a green validation was followed by
a 400 on Run. The real app runs here; the strict checker is the library's own.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from api.routes import data as data_routes  # noqa: E402
from config import settings  # noqa: E402
from py_hardhat.formula_safety import validate_formula as strict_validate  # noqa: E402

COLUMNS = ["y", "x1", "x2", "cat", "datetime"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("UPLOAD_DIR", "RESULTS_DIR"):
        folder = tmp_path / name.lower()
        folder.mkdir()
        monkeypatch.setattr(settings, name, folder)
    before = set(data_routes._data_cache)
    from main import app

    try:
        yield TestClient(app)
    finally:
        for key in set(data_routes._data_cache) - before:
            data_routes._data_cache.pop(key, None)


def _validate(client, formula: str, columns=COLUMNS) -> dict:
    body = {"formula": formula}
    if columns is not None:
        body["columns"] = columns
    response = client.post("/api/formula/validate", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _run_accepts(formula: str, columns=COLUMNS) -> bool:
    """Whether the run route's formula check lets ``formula`` through."""
    try:
        strict_validate(formula, columns)
    except ValueError:
        return False
    return True


def _names(formula: str) -> list:
    return sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)) - {"C", "Q", "I"})


def test_every_served_template_passes_validate_and_the_run_check(client):
    templates = client.get("/api/formula/templates").json()
    assert len(templates) >= 3
    for template in templates:
        formula = template["formula"]
        columns = _names(formula)
        assert _run_accepts(formula, columns), f"the run route refuses template {formula!r}"
        result = _validate(client, formula, columns)
        assert result["valid"] is True, (formula, result["errors"])
        assert result["errors"] == []


def test_the_interaction_template_is_still_offered_in_a_form_that_runs(client):
    templates = {t["name"]: t["formula"] for t in client.get("/api/formula/templates").json()}
    assert "I(" not in "".join(templates.values())
    interaction = templates["With Interaction"]
    result = _validate(client, interaction, ["y", "x1", "x2"])
    assert result["valid"] is True
    assert result["resolved_predictors"] == ["x1", "x2"]


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ x1 + I(x1**2)",
        "y ~ x1 + x2 + I(x1*x2)",
        'y ~ x1 + I(__import__("os").getcwd())',
        "y ~ x1 + x2.shift(1)",
        "y ~ x1 + x2[0]",
    ],
)
def test_a_formula_the_run_route_refuses_is_not_valid(client, formula):
    assert not _run_accepts(formula)
    with pytest.raises(ValueError) as refused:
        strict_validate(formula, COLUMNS)
    result = _validate(client, formula)
    assert result["valid"] is False
    assert str(refused.value) in result["errors"]


@pytest.mark.parametrize(
    "formula, predictors",
    [
        ("y ~ x1 + x2", ["x1", "x2"]),
        ("y ~ .", ["x1", "x2", "cat", "datetime"]),
        ("y ~ . - datetime", ["x1", "x2", "cat"]),
        ("y ~ x1 + x2 + x1:x2", ["x1", "x2"]),
        ("y ~ x1*x2", ["x1", "x2"]),
        ("y ~ x1 + C(cat)", ["x1", "cat"]),
    ],
)
def test_a_formula_the_run_route_accepts_stays_valid(client, formula, predictors):
    assert _run_accepts(formula)
    result = _validate(client, formula)
    assert result["valid"] is True, result["errors"]
    assert result["resolved_predictors"] == predictors


def test_an_unknown_predictor_is_reported_once(client):
    result = _validate(client, "y ~ x1 + x9")
    assert result["valid"] is False
    assert result["errors"] == ["Predictor 'x9' not found in data columns"]


def test_without_columns_the_structure_is_still_checked(client):
    assert _validate(client, "y ~ x1 + x2", columns=None)["valid"] is True
    refused = _validate(client, "y ~ x1 + I(x1**2)", columns=None)
    assert refused["valid"] is False
    assert any("I()" in error for error in refused["errors"])


def test_validate_reports_the_message_the_run_route_answers_with(client):
    frame = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x1": [0.1, 0.2, 0.3, 0.4]})
    buf = io.StringIO()
    frame.to_csv(buf, index=False)
    upload = client.post(
        "/api/data/upload", files={"file": ("d.csv", buf.getvalue().encode(), "text/csv")}
    )
    assert upload.status_code == 200, upload.text
    file_id = upload.json()["file_id"]
    formula = "y ~ x1 + I(x1**2)"

    run = client.post(
        "/api/workflow/run",
        json={
            "data_file_id": file_id,
            "column_roles": {"target": "y", "predictors": ["x1"]},
            "split_config": {"type": "initial_split", "prop": 0.75},
            "recipes": [{"name": "R1", "formula": formula, "steps": []}],
            "models": [
                {"name": "Linear", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
            ],
            "workflow_set": {"mode": "cross", "fit_mode": "standard"},
            "tuning": {"method": "none"},
            "cv": {"type": "vfold_cv", "v": 2, "enabled": False},
            "metrics": {"primary": "rmse", "all": ["rmse"]},
            "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
        },
    )
    assert run.status_code == 400, run.text
    run_detail = run.json()["detail"]
    assert run_detail.startswith("Invalid formula in recipe 'R1': ")
    reason = run_detail[len("Invalid formula in recipe 'R1': ") :]

    result = client.post(
        "/api/formula/validate", json={"formula": formula, "data_file_id": file_id}
    ).json()
    assert result["valid"] is False
    assert reason in result["errors"]
