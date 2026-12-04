"""A model that needs a date column is refused before the run, by name.

``POST /api/workflow/validate`` used to answer ``valid: true`` for ARIMA on a
file with no date column; the run then failed that workflow with the library's
"No datetime column found". The route now returns a blocking error naming the
model, and the builder's own list of such models is checked against the engine
registry here so the two cannot drift.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND = Path(__file__).resolve().parents[1] / "backend"
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(BACKEND))

from api.routes.data import _data_cache  # noqa: E402
from services.model_requirements import date_required_message, needs_date_column  # noqa: E402


@pytest.fixture(scope="module")
def client():
    from main import app

    return TestClient(app)


def _frame(n: int = 40, *, with_date: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "y": np.cumsum(rng.normal(size=n)) + 50.0,
        }
    )
    if with_date:
        frame.insert(0, "date", pd.date_range("2021-01-01", periods=n, freq="MS"))
    return frame


def _payload(file_id: str, model_type: str, engine: str, *, date_role=None, name=None) -> dict:
    roles = {"target": "y", "predictors": ["x1", "x2"]}
    if date_role:
        roles["date"] = date_role
    return {
        "data_file_id": file_id,
        "column_roles": roles,
        "split_config": {"type": "initial_split", "prop": 0.8},
        "recipes": [{"name": "base", "formula": "y ~ x1 + x2", "steps": []}],
        "models": [
            {"name": name or model_type, "model_type": model_type, "engine": engine, "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard"},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 5},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "random_seed": 42},
    }


def _validate(client, file_id: str, frame: pd.DataFrame, **kwargs) -> dict:
    _data_cache[file_id] = frame
    try:
        response = client.post("/api/workflow/validate", json=_payload(file_id, **kwargs))
        assert response.status_code == 200, response.text
        return response.json()
    finally:
        _data_cache.pop(file_id, None)


def test_arima_on_a_file_with_no_date_column_is_refused_by_name(client):
    body = _validate(
        client,
        "u12_nodate",
        _frame(),
        model_type="arima_reg",
        engine="statsmodels",
        name="ARIMA",
    )
    assert body["valid"] is False
    assert body["errors"] == [
        "ARIMA needs a date column. Assign one on the Data tab, or disable this model."
    ]


def test_the_refusal_matches_a_real_fit_failure():
    """The rule is the library's: the same fit raises on this data."""
    import py_parsnip

    assert needs_date_column("arima_reg", "statsmodels") is True
    with pytest.raises(ValueError, match="No datetime column found"):
        py_parsnip.arima_reg().set_engine("statsmodels").fit(_frame(), "y ~ x1 + x2")


def test_arima_with_an_assigned_date_column_passes(client):
    body = _validate(
        client,
        "u12_dated",
        _frame(with_date=True),
        model_type="arima_reg",
        engine="statsmodels",
        date_role="date",
    )
    assert not [e for e in body["errors"] if "date column" in e], body["errors"]


def test_an_unassigned_date_typed_column_is_not_a_refusal(client):
    """The run picks up a column read as a date, so this is not certain to fail."""
    body = _validate(
        client,
        "u12_unassigned",
        _frame(with_date=True),
        model_type="arima_reg",
        engine="statsmodels",
    )
    assert not [e for e in body["errors"] if "needs a date column" in e], body["errors"]


@pytest.mark.parametrize(
    "model_type, engine",
    [("linear_reg", "sklearn"), ("rand_forest", "sklearn"), ("window_reg", "parsnip")],
)
def test_models_that_fit_without_a_date_are_not_refused(client, model_type, engine):
    body = _validate(client, f"u12_{model_type}", _frame(), model_type=model_type, engine=engine)
    assert not [e for e in body["errors"] if "date column" in e], body["errors"]


def test_window_reg_really_fits_without_a_date_column():
    import py_parsnip

    assert needs_date_column("window_reg", "parsnip") is False
    py_parsnip.window_reg().fit(_frame(), "y ~ x1")


def test_unknown_or_empty_model_types_need_nothing():
    assert needs_date_column(None) is False
    assert needs_date_column("") is False
    assert needs_date_column("not_a_model") is False
    assert needs_date_column("../../etc/passwd", "sklearn") is False


def test_message_is_plain_text():
    message = date_required_message("ARIMA")
    assert "Traceback" not in message and "/api/" not in message


def _frontend_date_required_types() -> set:
    source = (FRONTEND / "src" / "utils" / "formulaValidation.ts").read_text()
    match = re.search(
        r"export const DATE_REQUIRED_MODEL_TYPES = new Set\(\[(.*?)\]\);", source, re.S
    )
    assert match, "DATE_REQUIRED_MODEL_TYPES is missing from formulaValidation.ts"
    return set(re.findall(r"'([a-z0-9_]+)'", match.group(1)))


def test_the_builders_list_matches_the_engine_registry():
    """The builder disables Start from its own list; it must be the registry's."""
    import py_parsnip  # noqa: F401
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    registered = {mtype for (mtype, _engine) in ENGINE_REGISTRY}
    needs = {mtype for mtype in registered if needs_date_column(mtype)}
    listed = _frontend_date_required_types()

    assert needs - listed == set(), "date-needing model types missing from the builder's list"
    # A listed type may be absent from this install's registry (an optional
    # engine), but one that is registered must really need the column.
    assert (
        listed & registered
    ) - needs == set(), "the builder blocks models that fit without a date"
