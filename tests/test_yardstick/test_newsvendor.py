import numpy as np
import pandas as pd
import pytest

from py_yardstick import newsvendor_cost, rmse
from ._gas import germany, ols_errors


def v(df, m, **kw):
    return float(df.loc[df["metric"] == m, "value"].iloc[0])


def test_known_answer():
    y = np.array([10.0, 10.0, 10.0])
    q = np.array([8.0, 10.0, 13.0])  # short 2 (cu=4 ->8), 0, over 3 (co=1 ->3) => 11/3
    r = newsvendor_cost(y, q, cu=4, co=1)
    assert v(r, "newsvendor_cost") == pytest.approx(11 / 3)
    assert v(r, "service_level") == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        newsvendor_cost(y, q, cu=0, co=1)


def test_real_data_rmse_best_not_cost_best():
    df = germany()
    y, mean_pred = ols_errors(df, ["temperature", "lag7"])
    tr = df[df["date"] < "2022-01-01"]
    # critical-ratio nomination: mean forecast + 0.8 quantile of train residuals
    trY, trP = ols_errors(
        df.assign(date=df["date"] + pd.Timedelta(days=0)), ["temperature", "lag7"]
    )
    # in-sample train residuals
    X = np.column_stack([np.ones(len(tr)), tr["temperature"], tr["lag7"]])
    beta = np.linalg.lstsq(X, tr["gas_demand"].to_numpy(), rcond=None)[0]
    res = tr["gas_demand"].to_numpy() - X @ beta
    q80 = mean_pred + np.quantile(res, 0.8)
    out = newsvendor_cost(y, pd.DataFrame({"mean": mean_pred, "q80": q80}), cu=4, co=1)
    c = out[out["metric"] == "newsvendor_cost"].set_index("forecast")["value"]
    assert c["q80"] < c["mean"]
    assert (
        rmse(pd.Series(y), pd.Series(q80))["value"].iloc[0]
        > rmse(pd.Series(y), pd.Series(mean_pred))["value"].iloc[0]
    )
