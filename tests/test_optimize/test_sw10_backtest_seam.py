"""A backtest prediction frame is legal new_data for optimize_path.

The frame from collect_predictions() has no decision column. optimize_path
writes the lever itself. This test records that seam on the current entry
points. It does not add an adapter.
"""

import numpy as np
import pandas as pd

from py_backtest import VintageCV, create_vintage_data
from py_optimize import optimize_path
from py_parsnip import linear_reg
from py_workflows import workflow
from py_workflowsets import WorkflowSet


def test_optimize_path_accepts_collect_predictions():
    rng = np.random.default_rng(0)
    n = 36
    x = rng.normal(2.0, 1.0, n)
    base = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x": x,
            "y": 2.0 * x + rng.normal(0.0, 0.1, n),
        }
    )
    vintage = create_vintage_data(base, "date", n_revisions=1, seed=0)
    cv = VintageCV(
        vintage,
        "as_of_date",
        "date",
        initial="18 months",
        assess="3 months",
        skip="6 months",
        future_predictors="first_release",
        outcome_col="y",
    )
    fitted = WorkflowSet.from_workflows(
        [workflow().add_formula("y ~ x").add_model(linear_reg())],
        ids=["lm"],
    ).fit_backtests(cv)
    predictions = fitted.collect_predictions()
    one = predictions[predictions["vintage_date"] == predictions["vintage_date"].iloc[0]]
    assert list(predictions.columns) == [
        ".pred",
        "actual",
        "residual",
        "date",
        "wflow_id",
        "vintage_date",
    ]

    fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(base)
    path = optimize_path(
        fit,
        one,
        {"x": {"low": 0.0, "high": 5.0}},
        objective="minimize",
        method="linprog",
        max_evals=20,
        seed=1,
    )
    assert path.method == "linprog"
    assert set(path.best_inputs) == {"x[t=0]", "x[t=1]", "x[t=2]"}
    assert all(value == 0.0 for value in path.best_inputs.values())
    table = path.path_table()
    assert len(table) == len(one)
    assert ".pred" in table.columns
