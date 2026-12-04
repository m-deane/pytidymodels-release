"""NestedWorkflowFit.sensitivity on a raw-path time-series panel (arima_reg, y ~ date + x).

Closes sensitivity-ts-defaults Open Question 2: the nested route already inherits the
time-series default perturb="raw" and never scores the datetime column.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg
from py_workflows import workflow


@pytest.fixture(scope="module")
def panel():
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
    df = pd.concat(rows, ignore_index=True)
    head = df.groupby("grp").head(100)
    train = head.reset_index(drop=True)
    test = df.drop(head.index).reset_index(drop=True)
    nested = (
        workflow()
        .add_formula("y ~ date + x")
        .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
        .fit_nested(train, group_col="grp")
    )
    assert set(nested.group_fits) == {"A", "B"}
    return nested, test


@pytest.mark.parametrize("method,kw", [("pfi", {"n_repeats": 3}), ("ale", {})])
def test_nested_ts_default_perturb_is_raw(panel, method, kw):
    nested, test = panel
    r = nested.sensitivity(test, method=method, **kw)
    assert r.perturb == "raw"
    assert set(r.scores["group"]) >= {"A", "B"}
    for g, fit in nested.group_fits.items():
        direct = fit.sensitivity(test[test.grp == g].drop(columns="grp"), method=method, **kw)
        assert direct.perturb == "raw"


@pytest.mark.parametrize("method,kw", [("pfi", {"n_repeats": 3}), ("oat", {}), ("pdp", {})])
def test_nested_ts_excludes_date_column(panel, method, kw):
    nested, test = panel
    s = nested.sensitivity(test, method=method, **kw).scores
    s = s[s["group"].isin(["A", "B"])]
    assert "date" not in set(s["feature"])
    for g in ("A", "B"):
        assert "x" in set(s[s["group"] == g]["feature"])
