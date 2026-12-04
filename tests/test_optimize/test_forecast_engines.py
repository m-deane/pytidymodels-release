"""Forecast-engine scoring for ``optimize_path`` (W3-A, AC 31-34).

``scorer="forecast"`` scores a horizon through one ``forecast()`` call per
candidate. ``optimize_inputs`` still refuses the same raw-path fit.
"""

import types

import numpy as np
import pandas as pd
import pytest

import py_optimize.forecast_score as forecast_score
from py_optimize import OptimizeResult, optimize_inputs, optimize_path
from py_workflows import forecast_table

_INTERVALS = (".pred_lower", ".pred_upper", ".conf_lo", ".conf_hi")


class _ArimaForecast:
    """Wave 1-C arima_reg mock plus a horizon ``forecast`` method."""

    def __init__(self, intervals=False):
        self.intervals = intervals
        self.calls = []
        self.refit_calls = 0
        spec = types.SimpleNamespace(model_type="arima_reg")
        self.fit = types.SimpleNamespace(spec=spec, engine="auto_arima")

    def forecast(self, horizon=None, new_data=None, conf_level=None):
        prices = np.asarray(new_data["price"], dtype=float).copy()
        self.calls.append(
            {"horizon": horizon, "conf_level": conf_level, "rows": len(new_data), "prices": prices}
        )
        frame = pd.DataFrame({".pred": prices})
        if self.intervals and conf_level is not None:
            width = 1.0 - float(conf_level)
            frame[".pred_lower"] = prices - width
            frame[".pred_upper"] = prices + width
        return frame

    def refit(self, *args, **kwargs):
        self.refit_calls += 1


class _TableForecast:
    """Duck-typed ForecastTable: ``conf_interval``, point column ``.value``."""

    def __init__(self):
        self.calls = []

    def forecast(self, new_data=None, h=None, conf_interval=0.95):
        self.calls.append({"h": h, "conf_interval": conf_interval, "rows": len(new_data)})
        prices = np.asarray(new_data["price"], dtype=float)
        return pd.DataFrame(
            {
                ".model_id": np.ones(len(prices), dtype=int),
                ".value": prices,
                ".conf_lo": prices - 0.5,
                ".conf_hi": prices + 0.5,
            }
        )


class _Repeat:
    """Predict a fixed vector, or its mean when the frame length differs."""

    formula = "y ~ x"

    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, new_data):
        if len(new_data) == len(self.values):
            predicted = self.values
        else:
            predicted = np.full(len(new_data), float(np.mean(self.values)))
        return pd.DataFrame({".pred": predicted})


def _capture_prediction_path(monkeypatch):
    seen = []
    original = forecast_score.prediction_path

    def wrapped(result):
        out = original(result)
        seen.append(out.copy())
        return out

    monkeypatch.setattr(forecast_score, "prediction_path", wrapped)
    return seen


def test_optimize_inputs_still_refuses_arima_reg():
    fit = _ArimaForecast()
    with pytest.raises(ValueError, match="arima_reg") as caught:
        optimize_inputs(
            fit,
            baseline={"price": 1.0},
            decision_vars={"price": (0.0, 2.0)},
        )
    message = str(caught.value)
    assert "raw-path" in message


def test_forecast_scorer_returns_path_of_length_h():
    fit = _ArimaForecast()
    stored = fit.fit
    new_data = pd.DataFrame({"price": [1.0, 1.5, 2.0]})
    result = optimize_path(
        fit,
        new_data,
        decision_vars={"price": (0.0, 3.0)},
        objective="maximize",
        reduce="sum",
        scorer="forecast",
        seed=0,
        n_starts=4,
        max_evals=80,
    )
    horizon = len(new_data)
    assert isinstance(result, OptimizeResult)
    assert result.best_path is not None
    assert len(result.best_path) == horizon
    assert list(result.best_path.columns) == ["price"]
    assert fit.refit_calls == 0
    assert fit.fit is stored
    assert fit.calls
    assert len(fit.calls) == result.n_evals
    assert len(fit.calls) < result.n_evals * horizon
    assert all(call["horizon"] == horizon for call in fit.calls)
    assert all(call["rows"] == horizon for call in fit.calls)
    assert all(call["conf_level"] is None for call in fit.calls)
    best = np.asarray(result.best_path["price"], dtype=float)
    assert best == pytest.approx([3.0, 3.0, 3.0], abs=1e-2)
    assert any(np.allclose(best, call["prices"]) for call in fit.calls)


def test_forecast_scorer_minimize_goes_to_lower_bound():
    """scorer='forecast' must wrap the reduced total, not search as maximize."""
    fit = _ArimaForecast()
    new_data = pd.DataFrame({"price": [1.0, 1.5]})
    result = optimize_path(
        fit,
        new_data,
        decision_vars={"price": (0.0, 2.0)},
        objective="minimize",
        reduce="sum",
        scorer="forecast",
        seed=0,
        n_starts=4,
        max_evals=80,
    )
    best = np.asarray(result.best_path["price"], dtype=float)
    assert best == pytest.approx([0.0, 0.0], abs=1e-2)
    assert result.predicted == pytest.approx(0.0, abs=1e-2)
    assert result.improvement == pytest.approx(
        float(np.sum(new_data["price"])) - result.predicted, abs=1e-2
    )


def test_forecast_scorer_target_hits_reduced_sum():
    fit = _ArimaForecast()
    new_data = pd.DataFrame({"price": [1.0, 1.5]})
    result = optimize_path(
        fit,
        new_data,
        decision_vars={"price": (0.0, 2.0)},
        objective="target",
        target=1.0,
        reduce="sum",
        scorer="forecast",
        seed=0,
        n_starts=4,
        max_evals=80,
    )
    best = np.asarray(result.best_path["price"], dtype=float)
    assert result.predicted == pytest.approx(1.0, abs=0.15)
    assert float(np.sum(best)) == pytest.approx(result.predicted, abs=1e-6)
    assert np.all(best >= -1e-6) and np.all(best <= 2.0 + 1e-6)


def test_engine_without_conf_int_scores_point_path(monkeypatch):
    seen = _capture_prediction_path(monkeypatch)
    fit = _ArimaForecast(intervals=False)
    new_data = pd.DataFrame({"price": [1.0, 2.0]})
    result = optimize_path(
        fit,
        new_data,
        decision_vars={"price": (0.0, 3.0)},
        objective="maximize",
        reduce="sum",
        scorer="forecast",
        seed=0,
        n_starts=2,
        max_evals=16,
    )
    assert len(result.best_path) == len(new_data)
    assert seen, "forecast scorer did not build a prediction path"
    assert all(call["conf_level"] is None for call in fit.calls)
    for frame in seen:
        assert ".pred" in frame.columns
        assert len(frame) == len(new_data)
        assert set(_INTERVALS).isdisjoint(frame.columns)


def test_interval_columns_preserved_when_conf_level_set(monkeypatch):
    seen = _capture_prediction_path(monkeypatch)
    fit = _ArimaForecast(intervals=True)
    new_data = pd.DataFrame({"price": [1.0, 2.0, 3.0]})
    result = optimize_path(
        fit,
        new_data,
        decision_vars={"price": (0.0, 4.0)},
        objective="maximize",
        reduce="sum",
        scorer="forecast",
        conf_level=0.8,
        seed=1,
        n_starts=2,
        max_evals=16,
    )
    assert len(result.best_path) == len(new_data)
    assert seen
    assert all(call["conf_level"] == 0.8 for call in fit.calls)
    width = 0.2
    for frame in seen:
        assert list(frame.columns)[:3] == [".pred", ".pred_lower", ".pred_upper"]
        assert ".conf_lo" not in frame.columns
        assert ".conf_hi" not in frame.columns
        assert len(frame) == len(new_data)
        assert np.allclose(frame[".pred_lower"], frame[".pred"] - width)
        assert np.allclose(frame[".pred_upper"], frame[".pred"] + width)

    seen.clear()
    table = _TableForecast()
    score_fn = forecast_score.make_forecast_score_fn(table, new_data, reduce="sum", conf_level=0.9)
    score, reported = score_fn(new_data)
    assert table.calls == [{"h": None, "conf_interval": 0.9, "rows": len(new_data)}]
    assert seen
    scored = seen[-1]
    prices = np.asarray(new_data["price"], dtype=float)
    assert ".pred" in scored.columns
    assert np.allclose(scored[".pred"], prices)
    assert np.allclose(scored[".conf_lo"], prices - 0.5)
    assert np.allclose(scored[".conf_hi"], prices + 0.5)
    assert ".pred_lower" not in scored.columns
    assert ".model_id" not in scored.columns
    assert score == pytest.approx(float(np.sum(prices)))
    assert reported == pytest.approx(score)

    holdout = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=4, freq="MS"),
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [2.0, 4.0, 5.0, 7.0],
        }
    )
    model = _Repeat([2.0, 3.0, 5.0, 6.0])
    calibrated = forecast_table(model, descriptions=["FIXED"]).calibrate(holdout)
    future = pd.DataFrame(
        {
            "date": pd.date_range("2020-05-01", periods=3, freq="MS"),
            "x": [8.0, 9.0, 10.0],
            "price": [1.0, 1.0, 1.0],
        }
    )
    seen.clear()
    table_score, table_reported = forecast_score.make_forecast_score_fn(
        calibrated, future, reduce="mean", conf_level=0.9
    )(future)
    real = seen[-1]
    assert ".pred" in real.columns
    assert ".conf_lo" in real.columns
    assert ".conf_hi" in real.columns
    assert ".pred_lower" not in real.columns
    assert len(real) == len(future)
    assert np.isfinite(real[".conf_lo"]).all()
    assert np.isfinite(real[".conf_hi"]).all()
    assert (real[".conf_lo"] <= real[".pred"]).all()
    assert (real[".pred"] <= real[".conf_hi"]).all()
    assert table_score == pytest.approx(float(real[".pred"].mean()))
    assert table_reported == pytest.approx(table_score)

    bare = _ArimaForecast(intervals=False)
    missing = forecast_score.make_forecast_score_fn(bare, new_data, conf_level=0.9)
    with pytest.raises(ValueError, match="interval") as caught:
        missing(new_data)
    assert "invent" in str(caught.value).lower()


def test_forecast_minimize_and_target_follow_the_point_path():
    """Minimize and target wrap the forecast point path. They do not maximize it.

    The mock forecast is the price path. ``reduce="sum"`` on two steps in
    ``[0, 5]`` is 0 at the lower bound and 10 at the upper bound. A search
    that treats the raw sum as higher-is-better lands on 5.
    """
    new_data = pd.DataFrame({"price": [1.0, 1.0]})
    common = dict(
        decision_vars={"price": (0.0, 5.0)},
        scorer="forecast",
        reduce="sum",
        seed=0,
        n_starts=4,
        max_evals=40,
    )
    minimized = optimize_path(_ArimaForecast(), new_data, objective="minimize", **common)
    assert minimized.best_path["price"].tolist() == pytest.approx([0.0, 0.0], abs=1e-2)
    assert minimized.predicted == pytest.approx(0.0, abs=1e-2)

    targeted = optimize_path(_ArimaForecast(), new_data, objective="target", target=0.0, **common)
    assert targeted.best_path["price"].tolist() == pytest.approx([0.0, 0.0], abs=1e-2)
    assert targeted.predicted == pytest.approx(0.0, abs=1e-2)


def test_forecast_cvar_uses_the_lower_interval_not_the_point_sum():
    """CVaR on a forecast path is the mean of the lower interval, then minimized.

    ``conf_level=0.8`` makes ``.pred_lower = price - 0.2``. At the lower
    bound that mean is -0.2. Scoring the point sum instead reports 0 or 10
    and, when the sum is treated as higher-is-better, selects price 5.
    """
    result = optimize_path(
        _ArimaForecast(intervals=True),
        pd.DataFrame({"price": [1.0, 1.0]}),
        decision_vars={"price": (0.0, 5.0)},
        objective="cvar",
        alpha=1.0,
        scorer="forecast",
        conf_level=0.8,
        reduce="sum",
        seed=0,
        n_starts=4,
        max_evals=40,
    )
    assert result.best_path["price"].tolist() == pytest.approx([0.0, 0.0], abs=1e-2)
    assert result.predicted == pytest.approx(-0.2, abs=1e-2)
