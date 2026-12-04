"""Regression tests for the warn-policy fixes (E1, E2).

- E1: the VintageCV first_release FutureWarning fires ONCE per VintageCV, not
  once per fold. A standalone VintageSplit still warns on every testing().
- E2: the py_backtest horizon plot functions pass zero_based=False, so they
  keep the legacy labels and emit no N8 FutureWarning.
"""

import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults, VintageCV
from py_backtest.vintage_split import VintageRSplit, VintageSplit

FR_MSG = "first releases published after vintage_date"


def _vintage_data(n=40):
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for k, lag in enumerate((0, 7, 14)):
            rows.append(
                {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "feature": 100.0 * (k + 1) + i,
                    "value": i + 0.1 * k,
                }
            )
    return pd.DataFrame(rows)


def _cv(policy="first_release"):
    return VintageCV(
        _vintage_data(),
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="value",
        future_predictors=policy,
    )


def _fr_warnings(rec):
    return [w for w in rec if issubclass(w.category, FutureWarning) and FR_MSG in str(w.message)]


def _testing_all(cv):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        for split in cv:
            split.testing()
    return _fr_warnings(rec)


# --------------------------------------------------------------------- E1
def test_vintage_cv_first_release_warns_once_per_cv():
    cv = _cv()
    assert len(cv) >= 2
    # Every fold needs the fallback (test dates are after the vintage date).
    for split in cv:
        test = split.testing()
        assert (test["date"] > split._split.vintage_date).any()
    assert len(_testing_all(_cv())) == 1


def test_standalone_split_warns_on_every_testing_call():
    fold = next(iter(_cv()))._split
    standalone = VintageRSplit(
        VintageSplit(
            data=fold.data,
            in_id=fold.in_id,
            out_id=fold.out_id,
            id="S1",
            vintage_date=fold.vintage_date,
            training_start=fold.training_start,
            training_end=fold.training_end,
            test_start=fold.test_start,
            test_end=fold.test_end,
            as_of_col=fold.as_of_col,
            date_col=fold.date_col,
            vintage_selection=fold.vintage_selection,
            outcome_col=fold.outcome_col,
            future_predictors="first_release",
        )
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        standalone.testing()
        standalone.testing()
    assert len(_fr_warnings(rec)) == 2


def test_unavailable_policy_never_warns():
    assert _testing_all(_cv("unavailable")) == []


def test_separate_cv_instances_each_warn_once():
    assert len(_testing_all(_cv())) == 1
    assert len(_testing_all(_cv())) == 1


def test_warn_state_not_in_repr():
    fold = next(iter(_cv()))._split
    assert "_warn_state" not in repr(fold)


# --------------------------------------------------------------------- E2
def _same_month_results():
    """Two workflows x three vintages, each with same-month (M+0) predictions."""
    rng = np.random.default_rng(0)
    wfs = {}
    for wf in ("wf_a", "wf_b"):
        folds = []
        for v in ("2023-01-01", "2023-02-01", "2023-03-01"):
            vd = pd.Timestamp(v)
            dates = [vd + pd.Timedelta(days=d) for d in (5, 15, 35, 45)]
            folds.append(
                {
                    "vintage_info": {"vintage_date": vd},
                    "predictions": pd.DataFrame(
                        {
                            "date": dates,
                            "actual": rng.normal(size=4),
                            ".pred": rng.normal(size=4),
                        }
                    ),
                    "metrics": pd.DataFrame({"metric": ["rmse"], "value": [1.0]}),
                }
            )
        wfs[wf] = {"wflow_id": wf, "folds": folds}
    return BacktestResults(wfs)


def _plot_fns():
    from py_backtest.visualizations.backtest_plots import (
        plot_horizon_error_timeline,
        plot_horizon_model_comparison,
    )

    return [
        lambda r: plot_horizon_error_timeline(r),
        lambda r: plot_horizon_model_comparison(r, plot_type="bar"),
        lambda r: plot_horizon_model_comparison(r, plot_type="box"),
    ]


@pytest.mark.parametrize("idx", range(3))
def test_horizon_plots_emit_no_n8_future_warning(idx):
    res = _same_month_results()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _plot_fns()[idx](res)


def test_horizon_plot_labels_unchanged_legacy():
    res = _same_month_results()
    ref = sorted(set(res.collect_predictions_by_horizon(zero_based=False)["relative_horizon"]))
    assert "0M ahead" not in ref
    for fn in _plot_fns():
        fig = fn(res)
        labels = set()
        # Bar-mode traces are empty on this data (pre-existing, separate bug).
        for tr in fig.data:
            if getattr(tr, "x", None) is not None:
                labels |= {x for x in tr.x if isinstance(x, str) and "ahead" in x}
            if getattr(tr, "name", None) and "ahead" in str(tr.name):
                labels.add(tr.name)
        assert labels <= set(ref)
        assert all("0M ahead" not in str(t.name) for t in fig.data)


def test_box_values_match_legacy_per_vintage_rmse():
    from py_backtest.visualizations.backtest_plots import plot_horizon_model_comparison
    from py_yardstick import rmse

    res = _same_month_results()
    preds = res.collect_predictions_by_horizon(zero_based=False)
    fig = plot_horizon_model_comparison(res, plot_type="box")
    for tr in fig.data:
        sub = preds[preds["wflow_id"] == tr.name]
        exp = [
            rmse(g["actual"], g[".pred"])["value"].iloc[0]
            for _, g in sub.groupby(["vintage_date", "relative_horizon"])
        ]
        assert np.allclose(sorted(tr.y), sorted(exp))


def test_public_api_default_still_warns_and_zero_based_true_gives_0m():
    res = _same_month_results()
    with pytest.warns(FutureWarning, match="zero_based=True"):
        res.collect_predictions_by_horizon()
    assert "0M ahead" in set(
        res.collect_predictions_by_horizon(zero_based=True)["relative_horizon"]
    )
