"""Two identical one-group vintage panels that differ only in the date column's name.
Backtests of both must give identical horizon predictions, horizon metrics and DM results."""
import warnings

import numpy as np
import pandas as pd

from py_backtest import VintageCV
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

warnings.simplefilter("ignore")


def panel(date_name):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    rows = []
    for d in dates:
        x, z = rng.normal(), rng.normal()
        y = 2 * x + rng.normal(0.3)
        for r in range(2):
            rows.append({date_name: d, "as_of": d + pd.DateOffset(months=1 + r),
                         "x": x + 0.01 * r, "z": z, "y": y + 0.05 * r})
    return pd.DataFrame(rows)


def backtest(date_name):
    wfs = WorkflowSet.from_cross(preproc=["y ~ x", "y ~ z"], models=[linear_reg()])
    cv = VintageCV(panel(date_name), as_of_col="as_of", date_column=date_name, initial=24, assess=3,
                   outcome_col="y", future_predictors="persistence")
    return wfs.fit_backtests(cv, metrics=metric_set(rmse), suppress_warnings=True)


DEFAULT = backtest("date")
CUSTOM = backtest("ds")
IDS = sorted(DEFAULT.results)
