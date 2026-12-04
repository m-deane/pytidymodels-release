"""fit_backtests() must refuse a VintageCV carrying group_by (pooled output
would silently drop the group column); direct VintageCV use is unchanged."""

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_backtest.backtest_results_grouped import BacktestResultsGrouped
from py_parsnip import linear_reg
from py_workflows.workflow import Workflow
from py_workflowsets import WorkflowSet


def _panel_vintage():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    frames = []
    for grp, intercept in (("A", 0.0), ("B", 5.0)):
        x = rng.normal(0, 1, len(dates))
        y = intercept + 1.2 * x + rng.normal(0, 0.3, len(dates))
        base = pd.DataFrame({"date": dates, "x": x, "y": y})
        vdf = create_vintage_data(
            base, date_column="date", n_revisions=2, revision_std=0.02, seed=0
        )
        vdf["group"] = grp
        frames.append(vdf)
    return pd.concat(frames, ignore_index=True)


def _cv(group_by):
    return VintageCV(
        _panel_vintage(),
        as_of_col="as_of_date",
        date_column="date",
        initial=8,
        assess=3,
        group_by=group_by,
        future_predictors="first_release",
    )


def _wf_set():
    wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
    return WorkflowSet.from_workflows([wf], ids=["lm"])


@pytest.mark.parametrize("group_by", ["group", ["group"]])
def test_fit_backtests_raises_for_cv_group_by(group_by):
    with pytest.raises(NotImplementedError, match=r"group_by.*fit_backtests_grouped"):
        _wf_set().fit_backtests(_cv(group_by))


def test_fit_backtests_group_col_deprecated_delegates():
    """group_col= is deprecated and delegates to fit_backtests_grouped (was NotImplementedError)."""
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    x = rng.normal(0, 1, len(dates))
    y = 1.2 * x + rng.normal(0, 0.3, len(dates))
    base = pd.DataFrame({"date": dates, "x": x, "y": y, "group": "A"})
    vintage = create_vintage_data(
        base, date_column="date", n_revisions=2, revision_std=0.02, seed=1
    )
    cv = VintageCV(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial=8,
        assess=3,
        future_predictors="first_release",
    )
    with pytest.warns(DeprecationWarning, match="group_col"):
        out = _wf_set().fit_backtests(cv, group_col="group")
    assert isinstance(out, BacktestResultsGrouped)


def test_direct_vintage_cv_group_by_unchanged():
    cv = _cv("group")
    train = cv[0].training()
    assert sorted(train["group"].unique()) == ["A", "B"]


def test_fit_backtests_grouped_accepts_cv_group_by():
    results = _wf_set().fit_backtests_grouped(_cv("group"), group_col="group")
    assert sorted(results.results["lm"]["groups"]) == ["A", "B"]


def test_fit_backtests_group_col_forwards_keep_fits():
    """The deprecated group_col= path passes keep_fits through to fit_backtests_grouped."""
    import warnings

    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    x = rng.normal(0, 1, len(dates))
    y = 1.2 * x + rng.normal(0, 0.3, len(dates))
    base = pd.DataFrame({"date": dates, "x": x, "y": y, "group": "A"})
    vintage = create_vintage_data(
        base, date_column="date", n_revisions=2, revision_std=0.02, seed=1
    )
    cv = VintageCV(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial=8,
        assess=3,
        future_predictors="first_release",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _wf_set().fit_backtests(cv, group_col="group", keep_fits=True)
    folds = [
        fold
        for wf in out.results.values()
        for grp in wf["groups"].values()
        for fold in grp["folds"]
    ]
    assert folds and all("fit" in fold for fold in folds)
