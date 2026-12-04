"""NestedWorkflowFit of arima_reg on a 2-group panel, y ~ date + x (each group 100 train rows)."""

import warnings

import numpy as np
import pandas as pd

from py_parsnip import arima_reg
from py_workflows import workflow

warnings.simplefilter("ignore")
rng = np.random.default_rng(3)
rows = []
for g, slope in (("A", 2.0), ("B", -1.5)):
    n = 120
    d = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x": rng.normal(size=n),
            "grp": g,
        }
    )
    d["y"] = 10 + slope * d.x + rng.normal(size=n) * 0.5
    rows.append(d)
DF = pd.concat(rows, ignore_index=True)
TRAIN = DF.groupby("grp").head(100).reset_index(drop=True)
TEST = DF.drop(DF.groupby("grp").head(100).index).reset_index(drop=True)
NESTED = (
    workflow()
    .add_formula("y ~ date + x")
    .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
    .fit_nested(TRAIN, group_col="grp")
)
assert set(NESTED.group_fits) == {"A", "B"}, NESTED.group_fits.keys()
