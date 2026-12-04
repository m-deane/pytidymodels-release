"""Shared fixture for the revision-panels-and-cvf ACs (run with repo root on sys.path)."""
import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.environ.get("PYTHONPATH", "").split(os.pathsep)[0] or os.getcwd()
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")


def panel_vintage(n_dates=48, groups=("A", "B"), n_vint=3, seed=0):
    """Long vintage panel: per (group, date), n_vint as-of rows with KNOWN revisions.

    Revision of (group g, date d) = final - first = (gi + 1) * 10 + k where k is the
    date index, so the oracle can be computed in closed form without the code under test.
    """
    rows = []
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="D")
    for gi, g in enumerate(groups):
        for k, d in enumerate(dates):
            first = 100.0 + 1000 * gi + k
            rev = (gi + 1) * 10 + k
            for v in range(n_vint):
                frac = v / (n_vint - 1)
                rows.append(
                    {
                        "group": g,
                        "date": d,
                        "as_of_date": d + pd.Timedelta(days=7 * (v + 1)),
                        "y": first + rev * frac,
                    }
                )
    return pd.DataFrame(rows)


def expected_revision(g_index, k):
    return (g_index + 1) * 10 + k


def make_results():
    """A real BacktestResults (2 workflows) and a REAL WorkflowSet.fit_resamples result."""
    from py_backtest import VintageCV, create_vintage_data
    from py_parsnip import linear_reg
    from py_rsample import vfold_cv
    from py_workflows import workflow
    from py_workflowsets import WorkflowSet
    from py_yardstick import mae, metric_set, rmse

    rng = np.random.RandomState(42)
    n = 200
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1, x2 = rng.randn(n), rng.randn(n)
    y = 2.0 * x1 + 1.5 * x2 + rng.randn(n) * 0.5
    final = pd.DataFrame({"date": dates, "x1": x1, "x2": x2, "y": y})
    vint = create_vintage_data(
        final, date_col="date", n_revisions=3, revision_std=0.05, revision_lag="7 days"
    )
    wf_set = WorkflowSet.from_workflows(
        [
            workflow().add_formula("y ~ x1").add_model(linear_reg()),
            workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()),
        ],
        ids=["simple", "full"],
    )
    cv = VintageCV(
        data=vint, as_of_col="as_of_date", date_col="date", initial="60 days",
        assess="20 days", skip="10 days", slice_limit=3, future_predictors="first_release",
    )
    bt = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))
    fr = wf_set.fit_resamples(vfold_cv(final, v=3), metrics=metric_set(rmse, mae))
    return bt, fr
