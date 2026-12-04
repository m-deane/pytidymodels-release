"""R-L06: direct multi-horizon helper (one model per lead)."""

import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_workflows import fit_direct_multi_horizon


def test_fit_direct_multi_horizon_returns_one_fit_per_h():
    n = 60
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n, freq="D"),
            "x1": rng.normal(0, 1, n),
            "sales": np.linspace(10, 20, n) + rng.normal(0, 0.2, n),
        }
    )
    fits = fit_direct_multi_horizon(
        df,
        "sales",
        horizons=[1, 3, 7],
        predictors=["x1"],
        model_spec=linear_reg(),
    )
    assert set(fits) == {1, 3, 7}
    for h, fit in fits.items():
        pred = fit.predict(df.dropna())
        assert ".pred" in pred.columns
        assert len(pred) > 0, h
