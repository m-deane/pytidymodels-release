"""An arima_reg raw-path fit and a linear_reg formula fit, both on y ~ date + x + z (daily dates)."""
import warnings

import numpy as np
import pandas as pd

from py_parsnip import arima_reg, linear_reg
from py_workflows import workflow

warnings.simplefilter("ignore")
rng = np.random.default_rng(1)
n = 120
DF = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"),
                   "x": rng.normal(size=n), "z": rng.normal(size=n)})
DF["y"] = 10 + 2 * DF.x + rng.normal(size=n) * 0.5
TRAIN, TEST = DF.iloc[:100], DF.iloc[100:]
TS_FIT = workflow().add_formula("y ~ date + x + z").add_model(
    arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0)).fit(TRAIN)
LM_FIT = workflow().add_formula("y ~ date + x + z").add_model(linear_reg()).fit(TRAIN)
