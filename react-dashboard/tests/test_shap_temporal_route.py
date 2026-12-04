"""POST /api/results/shap-temporal aggregates mean |SHAP| on the named split."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip import linear_reg  # noqa: E402
from py_workflows import workflow  # noqa: E402


def _frame(n=24):
    rng = np.random.default_rng(0)
    price = np.linspace(1.0, 4.0, n)
    promo = rng.normal(size=n)
    sales = 1.5 * price + 0.2 * promo
    return pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "price": price,
            "promo": promo,
            "sales": sales,
        }
    )


def _linear(frame):
    return workflow().add_formula("sales ~ price + promo").add_model(linear_reg()).fit(frame)


class _UnavailableFit:
    def __init__(self, model_type, exc):
        self.spec = type("Spec", (), {"model_type": model_type})()
        self.fit_data = {"original_training_data": _frame(8)}
        self._exc = exc

    def explain(self, data, **kwargs):
        raise self._exc


def _request(model_ids, period="observation"):
    from api.routes.results import ShapTemporalRequest

    return ShapTemporalRequest(
        job_id="job1",
        model_ids=model_ids,
        split="train",
        period=period,
    )


def test_linear_mean_abs_shap_matches_explain():
    pytest.importorskip("shap")
    from api.routes.results import _aggregate_abs_shap, compare_shap_temporal

    frame = _frame()
    fit = _linear(frame)
    monkey = pytest.MonkeyPatch()
    monkey.setattr("api.routes.results._load_fitted_workflows", lambda job_id: {"linear": fit})
    try:
        response = compare_shap_temporal(_request(["linear"], period="month"))
    finally:
        monkey.undo()

    explained = fit.explain(frame, check_additivity=False)
    expected = _aggregate_abs_shap(explained, "month")
    assert response.split == "train"
    assert response.n_rows == len(frame)
    assert response.n_available == len(frame)
    assert response.sampled is False
    assert response.points
    got = {(point.feature, point.period): point.mean_abs_shap for point in response.points}
    for row in expected.itertuples(index=False):
        assert got[(row.feature, row.period)] == pytest.approx(float(row.mean_abs_shap))


def test_second_call_uses_the_job_cache(monkeypatch):
    pytest.importorskip("shap")
    from api.routes.results import _shap_frame_cache, compare_shap_temporal

    frame = _frame()
    fit = _linear(frame)
    calls = {"n": 0}
    original = fit.explain

    def counting(data, **kwargs):
        calls["n"] += 1
        return original(data, **kwargs)

    fit.explain = counting
    _shap_frame_cache.clear()
    monkeypatch.setattr(
        "api.routes.results._load_fitted_workflows",
        lambda job_id: {"linear": fit},
    )

    compare_shap_temporal(_request(["linear"]))
    compare_shap_temporal(_request(["linear"], period="month"))
    assert calls["n"] == 1


@pytest.mark.parametrize(
    "model_type, exc, expected",
    [
        (
            "arima_reg",
            NotImplementedError("raw-path time-series engines"),
            "SHAP is not available for raw-path time-series engines such as arima_reg. "
            "Use resample importance instead.",
        ),
        (
            "logistic_bayes",
            NotImplementedError("SHAP is not supported for Bayesian/PyMC fits"),
            "SHAP is not available for Bayesian engines such as logistic_bayes. "
            "Use resample importance instead.",
        ),
        (
            "linear_reg",
            ImportError("SHAP package not installed"),
            "SHAP is not installed. Install the interpret extra",
        ),
    ],
)
def test_unavailable_engines_return_422(monkeypatch, model_type, exc, expected):
    from api.routes.results import compare_shap_temporal

    monkeypatch.setattr(
        "api.routes.results._load_fitted_workflows",
        lambda job_id: {"model": _UnavailableFit(model_type, exc)},
    )
    with pytest.raises(HTTPException) as caught:
        compare_shap_temporal(_request(["model"]))
    assert caught.value.status_code == 422
    assert expected in caught.value.detail
    assert "Use resample importance instead." in caught.value.detail
