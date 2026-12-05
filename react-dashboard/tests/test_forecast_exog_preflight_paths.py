"""Forecast route preflight for models that read exogenous predictors.

``_raise_if_exog_missing`` works out which raw columns the future rows must
carry and refuses a forecast whose rows lack some of them with a 422 that
names each one. A formula fit needs what its model reads; a recipe fit needs
what its prepared recipe cannot bake without, which covers steps that rename
or combine their inputs (step_poly, step_ns, step_pca, step_ica, step_lag
then step_rm). These cases cover those recipes, raw-path engines, partial
future rows, global fits, a date-feature recipe that must keep forecasting
from a horizon, and the order of checks when the horizon phrase is invalid.
Where the guidance names columns, posting the real held-back rows with
exactly those columns must forecast. A recipe with lag steps reads the rows
before each future row, so its rows must start right after the fitted history
(the 80% training split); rows that skip past it get a 422 naming that date,
and rows from that date forecast.

Each fit runs through ``execute_workflow_sync`` (what ``/api/workflow/run``
calls) on ``_md/__data/preem.csv`` with its last 12 rows held back, or on
``_md/__data/refinery_margins.csv`` for the grouped fits.
"""

from __future__ import annotations

import re
import sys
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))

from api.routes import forecast as forecast_route  # noqa: E402
from services.workflow_executor import execute_workflow_sync  # noqa: E402

DATA = REPO / "_md" / "__data" / "preem.csv"
PREDICTORS = [
    "mean_med_diesel_crack_input1_trade_month_lag2",
    "mean_nwe_hsfo_crack_trade_month_lag1",
    "mean_nwe_lsfo_crack_trade_month",
    "mean_sing_vlsfo_crack_trade_month_lag3",
    "new_sweet_sr_margin",
]
FORMULA = "target ~ " + " + ".join(PREDICTORS)
EXOG_ROLES = {"target": "target", "date": "date", "predictors": PREDICTORS}
NO_PREDICTOR_ROLES = {"target": "target", "date": "date", "predictors": []}
LINEAR = {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
HOLDOUT = 12


LIBRARY_WORDING = (
    "not found in data",
    "apply_at_inference",
    "Required base columns",
    "Required column",
    "missing predictor columns",
    "Expected original",
)
REFINERY = REPO / "_md" / "__data" / "refinery_margins.csv"
COUNTRIES = ["Germany", "Italy", "Netherlands"]
REFINERY_PREDICTORS = ["brent", "dubai", "wti"]
NESTED_FIT_MODE = "Nested (per-group models)"


def _preem() -> pd.DataFrame:
    return pd.read_csv(DATA, encoding="utf-8-sig")


def _train() -> pd.DataFrame:
    return _preem().iloc[:-HOLDOUT]


def _held_back(columns) -> pd.DataFrame:
    """The real held-back rows of preem.csv: the date plus ``columns``."""
    return _preem().iloc[-HOLDOUT:][["date", *columns]]


def _refinery():
    """Three countries of refinery_margins.csv: training rows and Germany's next 12 rows."""
    frame = pd.read_csv(REFINERY)
    frame = frame[frame["country"].isin(COUNTRIES)]
    train = frame[frame["date"] < "2021-01-01"]
    future = frame[(frame["date"] >= "2021-01-01") & (frame["country"] == "Germany")]
    return train, future.head(HOLDOUT)


def _fit(tmp_path, monkeypatch, frame, roles, recipe, model, fit_mode="standard"):
    """Fit through the dashboard executor; return a forecast-route client and the job id."""
    job_id = str(uuid.uuid4())
    csv = tmp_path / "train.csv"
    frame.to_csv(csv, index=False)
    config = {
        "column_roles": roles,
        "split_config": {"type": "initial_time_split", "prop": 0.8},
        "recipes": [recipe],
        "models": [model],
        "workflow_set": {"mode": "cross", "fit_mode": fit_mode},
        "tuning": {"method": "none"},
        "cv": {"type": "time_series_cv", "enabled": False, "initial": 30, "assess": 6},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "random_seed": 1},
    }
    execute_workflow_sync(str(csv), config, tmp_path, job_id)
    assert (tmp_path / f"{job_id}_fitted.pkl").exists(), "executor did not persist a fitted pickle"
    monkeypatch.setattr(forecast_route.settings, "RESULTS_DIR", tmp_path)
    app = FastAPI()
    app.include_router(forecast_route.router, prefix="/api/forecast")
    return TestClient(app), job_id


def _post(client, job_id, model_id, new_data=None, **body_extra):
    """POST /api/forecast/generate as ForecastPanel does (horizon 12 unless given)."""
    body = {"workflow_id": job_id, "frequency": "auto", "model_id": model_id}
    body.update(body_extra)
    if "horizon" not in body and "h" not in body:
        body["horizon"] = HOLDOUT
    if new_data is not None:
        body["new_data"] = new_data.to_dict(orient="records")
    return client.post("/api/forecast/generate", json=body)


def _forecast(tmp_path, monkeypatch, frame, roles, recipe, model, model_id, **body_extra):
    """Fit through the dashboard executor, then POST a horizon-only forecast."""
    client, job_id = _fit(tmp_path, monkeypatch, frame, roles, recipe, model)
    return _post(client, job_id, model_id, **body_extra)


def _named(detail: str):
    """The parenthesised predictor list of the horizon-only guidance."""
    return detail.split("(", 1)[1].split(")", 1)[0].split(", ")


def _assert_guidance(response, expected):
    """A 422 with the exogenous guidance naming exactly ``expected``, in training order."""
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "exogenous" in detail.lower(), detail
    leaked = [words for words in LIBRARY_WORDING if words in detail]
    assert not leaked, f"library wording reached the user: {leaked}: {detail}"
    assert _named(detail) == list(expected), detail
    return detail


def _assert_forecasts(response):
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["is_real"] is True
    assert len(body["predictions"]) == HOLDOUT
    return body


_GAP_START = re.compile(r"the first future row must be (\d{4}-\d{2}-\d{2})")


def _assert_history_gap(response) -> str:
    """A 422 saying the rows must start after the fitted history; returns that date."""
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "do not continue the data this model was fit on" in detail, detail
    assert [words for words in LIBRARY_WORDING if words in detail] == [], detail
    assert "new_data" not in detail, detail
    match = _GAP_START.search(detail)
    assert match, detail
    return match.group(1)


def _rows_from(start: str, columns, frame=None) -> pd.DataFrame:
    """``HOLDOUT`` real rows of ``frame`` (preem.csv) from ``start``: the date plus ``columns``."""
    frame = _preem() if frame is None else frame
    rows = frame[pd.to_datetime(frame["date"]) >= pd.Timestamp(start)].head(HOLDOUT)
    assert len(rows) == HOLDOUT
    return rows[["date", *columns]]


def test_arima_with_predictors_gets_exog_guidance(tmp_path, monkeypatch):
    """Raw-path engines keep their inputs in a dict blueprint's ``exog_vars``."""
    response = _forecast(
        tmp_path,
        monkeypatch,
        _train(),
        EXOG_ROLES,
        {"name": "formula", "formula": FORMULA, "steps": []},
        {"name": "ar", "model_type": "arima_reg", "engine": "statsmodels", "params": {}},
        "formula_1_arima_reg",
    )

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "exogenous" in detail.lower(), detail
    missing = [name for name in PREDICTORS if name not in detail]
    assert not missing, f"guidance does not name {missing}: {detail}"


def test_dot_formula_guidance_names_every_predictor(tmp_path, monkeypatch):
    """``target ~ .`` on preem reads more than five columns; all must be named."""
    frame = _train()
    expected = [column for column in frame.columns if column not in ("date", "target")]
    assert len(expected) > 5

    response = _forecast(
        tmp_path,
        monkeypatch,
        frame,
        NO_PREDICTOR_ROLES,
        {"name": "formula", "formula": "target ~ .", "steps": []},
        LINEAR,
        "formula_1_linear_reg",
    )

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "..." not in detail
    # The parenthesised list is exactly the predictors, in training-column order.
    named = detail.split("(", 1)[1].split(")", 1)[0].split(", ")
    assert named == expected, detail


def test_date_feature_recipe_still_forecasts_from_a_horizon(tmp_path, monkeypatch):
    """Fourier terms are rebuilt from the generated future dates: no refusal."""
    response = _forecast(
        tmp_path,
        monkeypatch,
        _train()[["date", "target"]],
        NO_PREDICTOR_ROLES,
        {
            "name": "fourier",
            "formula": "target ~ .",
            "steps": [
                {
                    "type": "step_fourier",
                    "params": {"period": 12, "K": 2},
                    "columns": {"all_of": ["date"]},
                }
            ],
        },
        LINEAR,
        "recipe_1_linear_reg",
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["is_real"] is True
    assert len(body["predictions"]) == HOLDOUT


def test_bad_horizon_phrase_is_reported_before_exog_guidance(tmp_path, monkeypatch):
    """An unsupported phrase stays a 400, as ``WorkflowFit.forecast`` reports it."""
    response = _forecast(
        tmp_path,
        monkeypatch,
        _train(),
        EXOG_ROLES,
        {"name": "formula", "formula": FORMULA, "steps": []},
        LINEAR,
        "formula_1_linear_reg",
        h="next spring",
    )

    assert response.status_code == 400, response.text
    assert "unsupported horizon" in response.json()["detail"]


def test_valid_horizon_phrase_on_exog_model_gets_exog_guidance(tmp_path, monkeypatch):
    """A phrase that resolves cleanly does not hide the exogenous refusal."""
    response = _forecast(
        tmp_path,
        monkeypatch,
        _train(),
        EXOG_ROLES,
        {"name": "formula", "formula": FORMULA, "steps": []},
        LINEAR,
        "formula_1_linear_reg",
        horizon="1 year",
    )

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    missing = [name for name in PREDICTORS if name not in detail]
    assert not missing, f"guidance does not name {missing}: {detail}"


NORMALIZE = {
    "type": "step_normalize",
    "params": {},
    "columns": {"selector": "all_numeric_predictors"},
}
RENAMING_STEPS = {
    "step_poly": [
        {"type": "step_poly", "params": {"degree": 2}, "columns": {"all_of": PREDICTORS}}
    ],
    "step_ns": [{"type": "step_ns", "params": {"deg_free": 3}, "columns": {"all_of": PREDICTORS}}],
    "step_pca": [
        NORMALIZE,
        {"type": "step_pca", "params": {"num_comp": 3}, "columns": {"all_of": PREDICTORS}},
    ],
    "step_ica": [
        NORMALIZE,
        {"type": "step_ica", "params": {"num_comp": 2}, "columns": {"all_of": PREDICTORS}},
    ],
}


@pytest.mark.parametrize("steps", list(RENAMING_STEPS.values()), ids=list(RENAMING_STEPS))
def test_recipe_that_renames_predictors_gets_guidance_that_forecasts(tmp_path, monkeypatch, steps):
    """The model reads only derived columns; the guidance names the raw inputs instead."""
    frame = _train()[["date", "target", *PREDICTORS]]
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        frame,
        EXOG_ROLES,
        {"name": "rec", "formula": FORMULA, "steps": steps},
        LINEAR,
    )

    detail = _assert_guidance(_post(client, job_id, "recipe_1_linear_reg"), PREDICTORS)

    _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", _held_back(_named(detail))))


def test_pca_on_the_full_frame_names_only_the_formula_inputs(tmp_path, monkeypatch):
    """PCA reads the five declared predictors; the three the formula leaves out are never read.

    The model formula comes from the recipe's formula (declared terms that
    survive plus the components), so the other three columns of the frame do
    not enter the model and are not asked for.
    """
    frame = _train()
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        frame,
        EXOG_ROLES,
        {"name": "rec", "formula": FORMULA, "steps": RENAMING_STEPS["step_pca"]},
        LINEAR,
    )

    detail = _assert_guidance(_post(client, job_id, "recipe_1_linear_reg"), PREDICTORS)

    _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", _held_back(_named(detail))))


def test_lags_of_removed_predictors_name_the_columns_step_lag_reads(tmp_path, monkeypatch):
    """step_lag then step_rm: the model reads only the lags, bake needs the originals.

    Columns the formula leaves out are not added back when step_rm drops the
    declared predictors, so the guidance names the five declared ones only.
    """
    frame = _train()
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        frame,
        EXOG_ROLES,
        {
            "name": "rec",
            "formula": FORMULA,
            "steps": [
                {"type": "step_lag", "params": {"lags": [1]}, "columns": {"all_of": PREDICTORS}},
                {"type": "step_rm", "params": {}, "columns": {"all_of": PREDICTORS}},
                {"type": "step_naomit", "params": {}, "columns": {}},
            ],
        },
        LINEAR,
    )

    detail = _assert_guidance(_post(client, job_id, "recipe_1_linear_reg"), PREDICTORS)

    # The lags read the rows before each future row, so the rows must start
    # right after the fitted history (the training split), not after the upload.
    start = _assert_history_gap(
        _post(client, job_id, "recipe_1_linear_reg", _held_back(_named(detail)))
    )
    _assert_forecasts(
        _post(client, job_id, "recipe_1_linear_reg", _rows_from(start, _named(detail)))
    )


def test_a_column_the_recipe_only_removes_is_not_asked_for(tmp_path, monkeypatch):
    """totaltar is in the training frame, but step_rm drops it before the model."""
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        _train(),
        EXOG_ROLES,
        {
            "name": "rec",
            "formula": FORMULA,
            "steps": [{"type": "step_rm", "params": {}, "columns": {"all_of": ["totaltar"]}}],
        },
        LINEAR,
    )

    detail = _assert_guidance(_post(client, job_id, "recipe_1_linear_reg"), PREDICTORS)

    _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", _held_back(_named(detail))))


@pytest.mark.parametrize(
    ("recipe", "model_id"),
    [
        ({"name": "formula", "formula": FORMULA, "steps": []}, "formula_1_linear_reg"),
        (
            {"name": "rec", "formula": FORMULA, "steps": RENAMING_STEPS["step_pca"]},
            "recipe_1_linear_reg",
        ),
    ],
    ids=["formula", "step_pca"],
)
def test_partial_future_rows_name_only_the_missing_predictors(
    tmp_path, monkeypatch, recipe, model_id
):
    frame = _train()[["date", "target", *PREDICTORS]]
    client, job_id = _fit(tmp_path, monkeypatch, frame, EXOG_ROLES, recipe, LINEAR)

    response = _post(client, job_id, model_id, _held_back(PREDICTORS[:3]))

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "exogenous" in detail.lower(), detail
    assert [words for words in LIBRARY_WORDING if words in detail] == [], detail
    assert detail.split("reads: ", 1)[1].split(". ", 1)[0] == ", ".join(PREDICTORS[3:]), detail


@pytest.mark.parametrize(
    "model",
    [
        {"name": "uc", "model_type": "unobs_comp_reg", "engine": "statsmodels", "params": {}},
        {
            "name": "ms",
            "model_type": "markov_switch_reg",
            "engine": "statsmodels",
            "params": {"switching_variance": False},
        },
    ],
    ids=["unobs_comp_reg", "markov_switch_reg"],
)
def test_raw_path_engines_that_keep_exog_on_the_fit_get_guidance(tmp_path, monkeypatch, model):
    """These engines record their predictors in fit_data, not on the blueprint."""
    model_id = "formula_1_" + model["model_type"]
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        _train(),
        EXOG_ROLES,
        {"name": "formula", "formula": FORMULA, "steps": []},
        model,
    )

    detail = _assert_guidance(_post(client, job_id, model_id), PREDICTORS)

    _assert_forecasts(_post(client, job_id, model_id, _held_back(_named(detail))))


def test_global_fit_names_its_group_column_apart_from_the_predictors(tmp_path, monkeypatch):
    train, future = _refinery()
    roles = {
        "target": "refinery_kbd",
        "date": "date",
        "group": "country",
        "predictors": REFINERY_PREDICTORS,
    }
    formula = "refinery_kbd ~ " + " + ".join(REFINERY_PREDICTORS)
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        train,
        roles,
        {"name": "formula", "formula": formula, "steps": []},
        LINEAR,
        fit_mode="global",
    )

    response = _post(client, job_id, "formula_1_linear_reg", group="Germany")

    detail = _assert_guidance(response, REFINERY_PREDICTORS)
    assert "plus the country of each row" in detail, detail
    rows = future[["date", "country", *REFINERY_PREDICTORS]]
    _assert_forecasts(_post(client, job_id, "formula_1_linear_reg", rows, group="Germany"))


def test_global_autoregressive_fit_points_to_the_nested_fit_mode(tmp_path, monkeypatch):
    """Outcome lags of a global fit cannot be extended from future rows of one group."""
    train, future = _refinery()
    roles = {"target": "refinery_kbd", "date": "date", "group": "country", "predictors": []}
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        train[["date", "country", "refinery_kbd"]],
        roles,
        {
            "name": "rec",
            "formula": "refinery_kbd ~ .",
            "steps": [
                {
                    "type": "step_lag",
                    "params": {"lags": [1, 2]},
                    "columns": {"all_of": ["refinery_kbd"]},
                },
                {"type": "step_naomit", "params": {}, "columns": {}},
            ],
        },
        LINEAR,
        fit_mode="global",
    )

    for rows in (None, future[["date", "country"]]):
        response = _post(client, job_id, "recipe_1_linear_reg", rows, group="Germany")
        assert response.status_code == 422, response.text
        detail = response.json()["detail"]
        assert NESTED_FIT_MODE in detail, detail
        assert "exogenous" not in detail.lower(), detail
        assert "switch to an autoregressive model" not in detail, detail
        assert [words for words in LIBRARY_WORDING if words in detail] == [], detail


@pytest.mark.parametrize(
    ("recipe", "model_id"),
    [
        ({"name": "formula", "formula": FORMULA, "steps": []}, "formula_1_linear_reg"),
        (
            {"name": "rec", "formula": FORMULA, "steps": RENAMING_STEPS["step_poly"]},
            "recipe_1_linear_reg",
        ),
    ],
    ids=["formula", "step_poly"],
)
def test_library_missing_column_error_becomes_the_guidance(tmp_path, monkeypatch, recipe, model_id):
    """With the preflight bypassed, the library's own column error is answered the same way."""
    frame = _train()[["date", "target", *PREDICTORS]]
    client, job_id = _fit(tmp_path, monkeypatch, frame, EXOG_ROLES, recipe, LINEAR)
    monkeypatch.setattr(forecast_route, "_raise_if_exog_missing", lambda *args, **kwargs: None)

    _assert_guidance(_post(client, job_id, model_id), PREDICTORS)


TARGET_LAG_STEPS = [
    {"type": "step_lag", "params": {"lags": [1, 2]}, "columns": {"all_of": ["target"]}},
    {"type": "step_naomit", "params": {}, "columns": {}},
]
REFINERY_LAG_STEPS = [
    {"type": "step_lag", "params": {"lags": [1, 2]}, "columns": {"all_of": ["refinery_kbd"]}},
    {"type": "step_naomit", "params": {}, "columns": {}},
]


def test_target_lag_rows_after_the_upload_get_the_date_the_fitted_history_needs(
    tmp_path, monkeypatch
):
    """The fit ends at the 80% split, so rows after the upload would lag the wrong months.

    Following the 422 (rows from the month after the split) forecasts, and each
    prediction is the recursion seeded with the fitted history's last targets.
    """
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        _train()[["date", "target", *PREDICTORS]],
        EXOG_ROLES,
        {"name": "rec", "formula": FORMULA, "steps": TARGET_LAG_STEPS},
        LINEAR,
    )
    fitted = joblib.load(tmp_path / f"{job_id}_fitted.pkl")
    wf_fit = fitted["recipe_1_linear_reg"] if isinstance(fitted, dict) else fitted
    history = wf_fit._raw_training_data
    assert pd.Timestamp(history["date"].iloc[-1]) == pd.Timestamp("2023-03-01")

    _assert_guidance(_post(client, job_id, "recipe_1_linear_reg"), PREDICTORS)
    gap = _post(client, job_id, "recipe_1_linear_reg", _held_back(PREDICTORS))
    start = _assert_history_gap(gap)
    assert start == "2023-04-01"
    assert "The rows supplied start at 2024-01-01" in gap.json()["detail"]
    assert "one row per month" in gap.json()["detail"]

    rows = _rows_from(start, PREDICTORS)
    body = _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", rows))
    assert body["dates"][0].startswith("2023-04-01")

    _, coefs, _ = wf_fit.extract_outputs()
    b = dict(zip(coefs["variable"], coefs["coefficient"]))
    lags = list(history["target"].astype(float).iloc[-2:])
    expected = []
    for _, row in rows.iterrows():
        value = b["Intercept"] + b["target_lag_1"] * lags[-1] + b["target_lag_2"] * lags[-2]
        value += sum(b[name] * float(row[name]) for name in PREDICTORS)
        expected.append(value)
        lags.append(value)
    np.testing.assert_allclose(body["predictions"], expected, rtol=1e-9)


@pytest.mark.parametrize("blank", ["", None], ids=["empty_cells", "nulls"])
def test_target_lag_rows_with_blank_target_cells_forecast(tmp_path, monkeypatch, blank):
    """A future CSV with an empty target column posts "" (or null) cells; they read as missing."""
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        _train()[["date", "target", *PREDICTORS]],
        EXOG_ROLES,
        {"name": "rec", "formula": FORMULA, "steps": TARGET_LAG_STEPS},
        LINEAR,
    )
    rows = _rows_from("2023-04-01", PREDICTORS)

    without = _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", rows))
    blanked = _assert_forecasts(
        _post(client, job_id, "recipe_1_linear_reg", rows.assign(target=blank))
    )

    np.testing.assert_allclose(blanked["predictions"], without["predictions"])


def test_nested_target_lag_rows_with_empty_target_cells_forecast(tmp_path, monkeypatch):
    """Per-group fits: rows after the upload get the group's start date; blank cells then forecast."""
    train, _ = _refinery()
    roles = {"target": "refinery_kbd", "date": "date", "group": "country", "predictors": []}
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        train[["date", "country", "refinery_kbd"]],
        roles,
        {"name": "rec", "formula": "refinery_kbd ~ .", "steps": REFINERY_LAG_STEPS},
        LINEAR,
        fit_mode="nested",
    )
    frame = pd.read_csv(REFINERY)
    germany = frame[frame["country"] == "Germany"]
    after_upload = germany[germany["date"] >= "2021-01-01"].head(HOLDOUT)

    rows = after_upload[["date", "country"]].assign(refinery_kbd="")
    start = _assert_history_gap(_post(client, job_id, "recipe_1_linear_reg", rows, group="Germany"))
    assert start < "2021-01-01"

    rows = _rows_from(start, ["country"], germany).assign(refinery_kbd="")
    body = _assert_forecasts(_post(client, job_id, "recipe_1_linear_reg", rows, group="Germany"))
    assert body["dates"][0].startswith(start)


def test_global_outcome_lag_with_predictors_points_to_the_nested_fit_mode(tmp_path, monkeypatch):
    """A global fit cannot extend outcome lags from one series' rows, whatever they carry.

    The formula reads the predictors but not the group column, so neither the
    horizon-only request nor rows with the predictors (with or without the
    group column, or with empty target cells) can forecast; each gets the
    Nested guidance naming the predictors the refit's future rows need.
    """
    train, future = _refinery()
    roles = {
        "target": "refinery_kbd",
        "date": "date",
        "group": "country",
        "predictors": REFINERY_PREDICTORS,
    }
    client, job_id = _fit(
        tmp_path,
        monkeypatch,
        train,
        roles,
        {
            "name": "rec",
            "formula": "refinery_kbd ~ " + " + ".join(REFINERY_PREDICTORS),
            "steps": REFINERY_LAG_STEPS,
        },
        LINEAR,
        fit_mode="global",
    )

    for rows in (
        None,
        future[["date", *REFINERY_PREDICTORS]],
        future[["date", "country", *REFINERY_PREDICTORS]],
        future[["date", "country", *REFINERY_PREDICTORS]].assign(refinery_kbd=""),
    ):
        response = _post(client, job_id, "recipe_1_linear_reg", rows, group="Germany")
        assert response.status_code == 422, response.text
        detail = response.json()["detail"]
        assert NESTED_FIT_MODE in detail, detail
        assert "future values of " + ", ".join(REFINERY_PREDICTORS) in detail, detail
        assert "exogenous" not in detail.lower(), detail
        assert [words for words in LIBRARY_WORDING if words in detail] == [], detail
