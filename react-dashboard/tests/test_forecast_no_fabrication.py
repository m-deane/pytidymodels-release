"""Regression tests for BE-2: the forecast endpoint must NOT fabricate a
flat-line naive-persistence forecast and label it as the model's forecast.

Fail-before: with results that contain only fitted values (no forecast rows and
no .pkl), ``_build_forecast_from_results`` returned ``[last_fitted_value] * h``
labelled as a real forecast.
Pass-after: it raises HTTP 404. Real forecast rows (split=='forecast') are still
returned and carry method='model_forecast' / is_real=True. The schema also
guarantees a fabricated fallback (if ever produced) would carry
method='naive_persistence_fallback' / is_real=False.
"""

import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from api.routes.forecast import _build_forecast_from_results, ForecastResult


def test_no_forecast_rows_raises_404_not_fabricated():
    """Only fitted values present -> must 404, never fabricate a flat line."""
    results = {
        "outputs": [
            {"date": "2020-01-01", "actual": 10.0, ".pred": 9.5, "split": "train"},
            {"date": "2020-01-02", "actual": 11.0, ".pred": 10.5, "split": "train"},
            {"date": "2020-01-03", "actual": 12.0, ".pred": 11.5, "split": "train"},
        ]
    }
    with pytest.raises(HTTPException) as exc:
        _build_forecast_from_results(results, horizon=6, frequency="D")
    assert exc.value.status_code == 404
    assert "No real forecast" in exc.value.detail


def test_real_forecast_rows_are_returned_and_flagged_real():
    """split=='forecast' rows are a genuine forecast -> returned, is_real=True."""
    results = {
        "outputs": [
            {"date": "2020-01-01", "actual": 10.0, ".pred": 9.5, "split": "train"},
            {"date": "2020-01-02", "actual": 11.0, ".pred": 10.5, "split": "train"},
            {"date": "2020-01-03", ".pred": 12.0, "split": "forecast"},
            {"date": "2020-01-04", ".pred": 12.5, "split": "forecast"},
        ]
    }
    result = _build_forecast_from_results(results, horizon=2, frequency="D")
    assert isinstance(result, ForecastResult)
    assert result.predictions == [12.0, 12.5]
    assert result.is_real is True
    assert result.method == "model_forecast"


def test_does_not_extend_forecast_beyond_real_points():
    """When horizon > available real forecast points, we do NOT pad by repeating
    the last value (that would fabricate points)."""
    results = {
        "outputs": [
            {"date": "2020-01-03", ".pred": 12.0, "split": "forecast"},
            {"date": "2020-01-04", ".pred": 12.5, "split": "forecast"},
        ]
    }
    result = _build_forecast_from_results(results, horizon=10, frequency="D")
    # Exactly the two real forecast points, no padding to 10.
    assert result.predictions == [12.0, 12.5]
    assert result.horizon == 2


def test_dedicated_forecasts_section_is_real():
    results = {
        "outputs": [],
        "predictions": [1],  # passes the "has outputs/predictions" guard
        "forecasts": [
            {"date": "2020-02-01", ".pred": 5.0},
            {"date": "2020-02-02", ".pred": 6.0},
        ],
    }
    result = _build_forecast_from_results(results, horizon=2, frequency="D")
    assert result.predictions == [5.0, 6.0]
    assert result.is_real is True
    assert result.method == "model_forecast"


def test_default_schema_flags_indicate_real_forecast():
    """The schema defaults must indicate a real forecast (never silently a
    fabricated one)."""
    fr = ForecastResult(
        dates=["2020-01-01"], predictions=[1.0], model_id="m", horizon=1, frequency="D"
    )
    assert fr.is_real is True
    assert fr.method == "model_forecast"


def test_exog_remediation_no_longer_cites_phantom_upload_route():
    """N2: remediation must not cite the never-implemented upload_new_data
    endpoint. It is read by an analyst, so it names every predictor and no
    endpoint or request field."""
    from api.routes.forecast import check_exog_forecast_feasibility

    msg = check_exog_forecast_feasibility(
        predictors=["x1", "x2"], date_col="date", new_data=None
    )
    assert msg is not None
    assert "upload_new_data" not in msg
    assert "(x1, x2)" in msg
    assert "future rows" in msg
    assert "new_data" not in msg
    assert "/api/" not in msg


def test_exog_remediation_clears_when_new_data_supplied():
    import pandas as pd
    from api.routes.forecast import check_exog_forecast_feasibility

    msg = check_exog_forecast_feasibility(
        predictors=["x1"],
        date_col="date",
        new_data=pd.DataFrame({"date": ["2021-01-01"], "x1": [1.0]}),
    )
    assert msg is None


def test_forecast_request_accepts_new_data_records():
    from api.routes.forecast import ForecastRequest

    req = ForecastRequest(
        workflow_id="job1",
        horizon=3,
        frequency="D",
        new_data=[{"date": "2021-01-01", "x1": 1.0}],
    )
    assert req.new_data is not None
    assert req.new_data[0]["x1"] == 1.0
