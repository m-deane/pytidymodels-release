"""Per-group BacktestResults from fit_backtests_grouped must support horizon metrics.

The ungrouped backtest path stores ``actual``, ``residual`` and the VintageCV
date column on each fold's predictions; the grouped path stored only the raw
model output, so ``get_group_results(g).compute_horizon_metrics()`` raised
``KeyError: 'date'``. Found by the gdist e2e notebook e2e-04, which had to
build one single-fold backtest per forecast date as a workaround.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflows import Workflow
from py_workflowsets import WorkflowSet


@pytest.fixture(scope="module")
def grouped_results():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2018-01-01", periods=48, freq="MS")
    frames = []
    for grp, slope in [("A", 2.0), ("B", -1.0)]:
        x1 = rng.standard_normal(len(dates))
        sub = pd.DataFrame(
            {"date": dates, "x1": x1, "y": slope * x1 + rng.normal(scale=0.3, size=len(dates))}
        )
        vdf = create_vintage_data(sub, date_col="date", n_revisions=2, revision_std=0.02, seed=1)
        vdf["group"] = grp
        frames.append(vdf)
    vintage_data = pd.concat(frames, ignore_index=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        vcv = VintageCV(
            data=vintage_data,
            as_of_col="as_of_date",
            date_column="date",
            initial=24,
            assess=3,
            skip=3,
            slice_limit=4,
            group_by="group",
            future_predictors="first_release",
        )
    wf = Workflow().add_formula("y ~ x1").add_model(linear_reg())
    wf_set = WorkflowSet.from_workflows([wf], ids=["wf1"])
    return wf_set.fit_backtests_grouped(vcv, group_col="group")


@pytest.mark.parametrize("group", ["A", "B"])
def test_group_predictions_carry_actual_residual_and_date(grouped_results, group):
    preds = grouped_results.get_group_results(group).collect_predictions()
    for col in ("actual", "residual", "date", ".pred"):
        assert col in preds.columns, f"{col!r} missing from group {group} predictions"
    assert np.allclose(preds["residual"], preds["actual"] - preds[".pred"])
    assert preds["date"].notna().all()


@pytest.mark.parametrize("group", ["A", "B"])
def test_group_horizon_metrics_compute(grouped_results, group):
    hm = grouped_results.get_group_results(group).compute_horizon_metrics(zero_based=False)
    assert not hm.empty
    assert {"metric", "value"} <= set(hm.columns)
    assert hm["value"].notna().any()
