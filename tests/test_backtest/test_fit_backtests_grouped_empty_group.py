"""R-N06: empty grouped-backtest groups are not counted as success."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_workflows.workflow import Workflow
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse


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


def test_fit_backtests_grouped_empty_group_warns():
    """A series with no fold that has both train and test rows is not a success.

    Group B only covers the last two dates, which never sit in both a training
    window and a test window together. group_by is set so VintageCV does not
    reject the panel.
    """
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    frames = []
    for grp, grp_dates, intercept in (("A", dates, 0.0), ("B", dates[-2:], 5.0)):
        x = rng.normal(0, 1, len(grp_dates))
        y = intercept + 1.2 * x + rng.normal(0, 0.3, len(grp_dates))
        base = pd.DataFrame({"date": grp_dates, "x": x, "y": y})
        vdf = create_vintage_data(
            base, date_column="date", n_revisions=2, revision_std=0.02, seed=0
        )
        vdf["group"] = grp
        frames.append(vdf)
    vintage = pd.concat(frames, ignore_index=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cv = VintageCV(
            vintage,
            as_of_col="as_of_date",
            date_column="date",
            initial=8,
            assess=3,
            group_by="group",
            future_predictors="first_release",
        )
        wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
        wf_set = WorkflowSet.from_workflows([wf], ids=["lm"])
        results = wf_set.fit_backtests_grouped(cv, metrics=metric_set(rmse, mae), group_col="group")
    messages = [str(w.message) for w in caught]
    assert any("0 folds" in m for m in messages), messages
    stored = results.results.get("lm", {}).get("groups", {})
    assert "A" in stored
    assert "B" not in stored
    assert len(stored["A"].get("folds") or []) > 0


def test_vintage_cv_raises_on_duplicate_dates_without_group_by():
    vintage = _panel_vintage()
    with pytest.raises(ValueError, match="group_by"):
        VintageCV(
            vintage,
            as_of_col="as_of_date",
            date_column="date",
            initial=8,
            assess=3,
            group_by=None,
        )


def test_vintage_cv_univariate_revisions_do_not_raise():
    """Ordinary vintage history (one series, many as-of dates) is not a panel."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=20, freq="D")
    base = pd.DataFrame({"date": dates, "x": rng.normal(0, 1, 20), "y": rng.normal(0, 1, 20)})
    vintage = create_vintage_data(
        base, date_column="date", n_revisions=2, revision_std=0.02, seed=0
    )
    cv = VintageCV(
        vintage,
        as_of_col="as_of_date",
        date_column="date",
        initial=8,
        assess=3,
        group_by=None,
    )
    assert len(cv) > 0
