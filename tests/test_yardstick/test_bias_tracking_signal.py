import numpy as np
import pandas as pd
import pytest

from py_yardstick import bias, tracking_signal
from ._gas import germany, ols_errors


def test_known_answer():
    y = np.array([10.0, 10.0, 10.0, 10.0])
    f = np.array([11.0, 12.0, 9.0, 12.0])  # errors 1,2,-1,2 -> mean 1.0 ; sum 4 ; MAD 1.5
    assert bias(y, f)["value"].iloc[0] == pytest.approx(1.0)
    assert tracking_signal(y, f)["value"].iloc[0] == pytest.approx(4 / 1.5)
    assert np.isnan(tracking_signal(y, y)["value"].iloc[0])


def test_nan_handling_and_columns():
    r = bias([1.0, np.nan, 3.0], [2.0, 5.0, 3.0])
    assert list(r.columns) == ["metric", "value"] and r["value"].iloc[0] == pytest.approx(0.5)


def test_real_data():
    df = germany()
    y, p = ols_errors(df, ["temperature", "lag7"])
    assert bias(y, p)["value"].iloc[0] == pytest.approx(np.mean(p - y))
    ts = tracking_signal(y, p)["value"].iloc[0]
    assert ts == pytest.approx(np.sum(p - y) / np.mean(np.abs(p - y)))
    # 2022 shock year: model fitted on earlier years is biased
    assert abs(ts) > 4
