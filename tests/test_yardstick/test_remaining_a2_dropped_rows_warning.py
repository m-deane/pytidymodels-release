"""Metrics warn (with counts) when NaN pairs / zero-actual MAPE rows are dropped."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_yardstick import rmse, mae, mape, smape


def test_rmse_warns_on_nan_pairs_and_value_unchanged():
    truth = pd.Series([1.0, 2.0, np.nan, 4.0])
    est = pd.Series([1.0, 2.5, 3.0, np.nan])
    with pytest.warns(UserWarning, match=r"rmse: dropped 2 of 4 rows"):
        out = rmse(truth, est)
    assert list(out.columns) == ["metric", "value"]
    assert out["value"].iloc[0] == pytest.approx(np.sqrt((0 + 0.25) / 2))


def test_mape_warns_on_zero_actual_and_nan():
    truth = pd.Series([0.0, 2.0, 4.0, np.nan])
    est = pd.Series([1.0, 3.0, 2.0, 1.0])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = mape(truth, est)
    msgs = [str(x.message) for x in w]
    assert any("mape: dropped 1 of 4 rows with zero actual" in m for m in msgs)
    assert any("mape: dropped 1 of 4 rows with NaN" in m for m in msgs)
    assert out["value"].iloc[0] == pytest.approx(np.mean([0.5, 0.5]) * 100)


@pytest.mark.parametrize("fn", [rmse, mae, mape, smape])
def test_no_warning_when_nothing_dropped(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fn(pd.Series([1.0, 2.0, 3.0]), pd.Series([1.5, 2.5, 2.0]))
