"""ForecasterDirect and ForecasterRecursiveMultiSeries engines."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skforecast")

from py_parsnip import linear_reg, recursive_reg
from py_parsnip.engine_registry import get_engine


def _daily(n=48):
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    y = np.sin(np.arange(n) / 3.0) + np.linspace(0, 1, n)
    return pd.DataFrame({"date": idx, "y": y, "x": np.arange(n, dtype=float)})


def _panel(n=36):
    frames = []
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    for name, scale in (("north", 1.0), ("south", 2.0)):
        frames.append(
            pd.DataFrame(
                {
                    "date": idx,
                    "id": name,
                    "y": scale * (np.arange(n, dtype=float) + 1.0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_direct_engine_forecasts_trained_horizon():
    data = _daily()
    spec = recursive_reg(
        base_model=linear_reg(),
        lags=5,
        steps=4,
        engine="skforecast_direct",
    )
    assert get_engine("recursive_reg", "skforecast_direct") is not None
    fit = spec.fit(data, formula="y ~ date")
    assert fit.fit_data["steps"] == 4
    future = pd.DataFrame({"date": pd.date_range("2020-02-18", periods=4, freq="D")})
    preds = fit.predict(future)
    assert list(preds.columns) == [".pred"]
    assert len(preds) == 4
    assert np.isfinite(preds[".pred"]).all()


def test_direct_engine_rejects_horizon_past_training():
    data = _daily()
    fit = recursive_reg(base_model=linear_reg(), lags=4, steps=2, engine="skforecast_direct").fit(
        data, formula="y ~ date"
    )
    future = pd.DataFrame({"date": pd.date_range("2020-02-18", periods=5, freq="D")})
    with pytest.raises(ValueError, match="trained for"):
        fit.predict(future)


def test_multiseries_engine_forecasts_each_series():
    data = _panel()
    spec = recursive_reg(
        base_model=linear_reg(),
        lags=3,
        series_col="id",
        engine="skforecast_multiseries",
    )
    fit = spec.fit(data, formula="y ~ date")
    assert set(fit.fit_data["series_ids"]) == {"north", "south"}
    future = pd.DataFrame(
        {
            "date": list(pd.date_range("2020-02-06", periods=2, freq="D")) * 2,
            "id": ["north", "north", "south", "south"],
        }
    )
    preds = fit.predict(future)
    assert ".pred" in preds.columns
    assert "id" in preds.columns
    assert set(preds["id"]) == {"north", "south"}
    assert len(preds) == 4
    assert np.isfinite(preds[".pred"]).all()


def test_multiseries_requires_series_col():
    data = _panel()
    spec = recursive_reg(base_model=linear_reg(), lags=3, engine="skforecast_multiseries")
    with pytest.raises(ValueError, match="series_col"):
        spec.fit(data, formula="y ~ date")
