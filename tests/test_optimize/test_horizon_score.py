"""Interval-aware horizon scoring (W1-C)."""

import types

import pandas as pd
import pytest

from py_optimize.predict import (
    assert_not_time_series,
    prediction_path,
    prediction_value,
    score_horizon,
)


def _mock_arima_reg():
    """Object whose stored spec model_type is arima_reg."""
    spec = types.SimpleNamespace(model_type="arima_reg")
    model_fit = types.SimpleNamespace(spec=spec, engine="auto_arima")
    return types.SimpleNamespace(fit=model_fit)


def test_prediction_path_preserves_interval_columns():
    """Keep the point path and any interval or quantile columns."""
    result = pd.DataFrame(
        {
            ".pred": [1.0, 4.0, 9.0],
            ".pred_lower": [0.5, 3.0, 8.0],
            ".pred_upper": [1.5, 5.0, 10.0],
            ".conf_lo": [0.2, 2.5, 7.5],
            ".conf_hi": [1.8, 5.5, 10.5],
            ".pred_q0.1": [0.4, 2.8, 7.8],
            ".pred_quantile_0.9": [1.6, 4.8, 9.6],
            "price": [10.0, 11.0, 12.0],
        }
    )
    path = prediction_path(result)
    assert list(path[".pred"]) == [1.0, 4.0, 9.0]
    assert list(path[".pred_lower"]) == [0.5, 3.0, 8.0]
    assert list(path[".pred_upper"]) == [1.5, 5.0, 10.0]
    assert list(path[".conf_lo"]) == [0.2, 2.5, 7.5]
    assert list(path[".conf_hi"]) == [1.8, 5.5, 10.5]
    assert list(path[".pred_q0.1"]) == [0.4, 2.8, 7.8]
    assert list(path[".pred_quantile_0.9"]) == [1.6, 4.8, 9.6]
    assert len(path) == len(result)


def test_score_horizon_sum_mean_last():
    """``[1, 2, 3]`` scores 6, 2, and 3 for sum, mean, and last."""
    frame = pd.DataFrame(
        {
            ".pred_lower": [10.0, 10.0, 10.0],
            ".pred": [1.0, 2.0, 3.0],
            ".pred_upper": [100.0, 100.0, 100.0],
        }
    )
    assert score_horizon(frame, reduce="sum") == 6
    assert score_horizon(frame, reduce="mean") == 2
    assert score_horizon(frame, reduce="last") == 3
    lower_sum = score_horizon(frame, reduce="sum", column=".pred_lower")
    assert lower_sum == 30


def test_prediction_value_still_prefers_point():
    columns = {".pred": [10.0], ".pred_lower": [1.0], ".pred_upper": [20.0]}
    frame = pd.DataFrame(columns)
    assert prediction_value(frame) == 10.0


def test_missing_intervals_are_not_invented():
    result = pd.DataFrame({".pred": [1.0, 2.0], "price": [3.0, 4.0]})
    path = prediction_path(result)
    assert list(path[".pred"]) == [1.0, 2.0]
    assert ".pred_lower" not in path.columns
    assert ".pred_upper" not in path.columns
    assert ".conf_lo" not in path.columns
    assert ".conf_hi" not in path.columns
    names = [str(column) for column in path.columns]
    assert not any(name.startswith(".pred_q") for name in names)


def test_assert_not_time_series_allow_horizon_flag():
    fit = _mock_arima_reg()
    with pytest.raises(ValueError, match="arima_reg"):
        assert_not_time_series(fit)
    with pytest.raises(ValueError, match="arima_reg"):
        assert_not_time_series(fit, allow_horizon=False)
    assert_not_time_series(fit, allow_horizon=True)
