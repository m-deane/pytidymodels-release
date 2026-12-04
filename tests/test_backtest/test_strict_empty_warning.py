"""Total backtest failure raises one aggregated UserWarning (plus, under the default
on_all_failed=None, one FutureWarning announcing that the default becomes 'raise').

Under the default VintageCV(future_predictors="unavailable"), test-date
predictors released after the forecast date are blanked, so every workflow can
fail. fit_backtests / fit_backtests_grouped report that once, even with
suppress_warnings=True, and grouped results keep the per-(workflow, group)
error messages.
"""

import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV
from py_backtest.backtest_results_grouped import BacktestResultsGrouped
from py_parsnip import linear_reg
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse


def _vintage_data(groups=None, n=40):
    """Every date is first released 7 days after it occurs, so test-date
    predictors are all unpublished at the forecast date."""
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rows = []
    for g in groups or [None]:
        for i, d in enumerate(dates):
            x = rng.normal()
            for lag in (7, 14):
                row = {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "x": x + 0.01 * lag,
                    "y": 2.0 * x + rng.normal(0, 0.1),
                }
                if g is not None:
                    row["grp"] = g
                rows.append(row)
    return pd.DataFrame(rows)


def _cv(data, **kw):
    return VintageCV(
        data,
        as_of_col="as_of_date",
        date_column="date",
        initial=20,
        assess=5,
        outcome_col="y",
        **kw,
    )


def _wf_set(formulas):
    return WorkflowSet.from_cross(formulas=formulas, models=[linear_reg()])


def _future_predictor_warnings(caught):
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "future_predictors" in str(w.message)
    ]


def test_fit_backtests_warns_once_when_all_fail():
    wf_set = _wf_set(["y ~ x", "y ~ x + date"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wf_set.fit_backtests(_cv(_vintage_data()), metrics=metric_set(rmse))
    hits = _future_predictor_warnings(caught)
    assert len(hits) == 1
    msg = str(hits[0].message)
    assert "All 2 backtest fit(s) failed" in msg
    first_error = next(iter(res.errors.values()))
    assert first_error in msg
    assert len(res.errors) == 2
    assert "persistence" in msg


def test_fit_backtests_grouped_warns_once_when_all_fail():
    wf_set = _wf_set(["y ~ x"])
    data = _vintage_data(groups=["A", "B"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wf_set.fit_backtests_grouped(
            _cv(data, group_by="grp"), group_col="grp", metrics=metric_set(rmse)
        )
    hits = _future_predictor_warnings(caught)
    assert len(hits) == 1
    msg = str(hits[0].message)
    assert "All 2 backtest fit(s) failed" in msg
    assert {g for _, g in res.errors} == {"A", "B"}
    assert len(res.errors) == 2
    assert next(iter(res.errors.values())) in msg


def test_partial_failure_warns_once_without_future_predictor_hint():
    wf_set = _wf_set(["y ~ x", "y ~ no_such_column"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wf_set.fit_backtests(
            _cv(_vintage_data(), future_predictors="first_release"),
            metrics=metric_set(rmse),
        )
    assert len(res.errors) == 1
    assert len(res.results) == 1
    assert _future_predictor_warnings(caught) == []
    partial = [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "1 of 2 backtest fit(s) failed" in str(w.message)
    ]
    assert len(partial) == 1
    assert not [w for w in caught if "All 1 backtest fit(s) failed" in str(w.message)]


def test_suppress_warnings_still_reports_total_failure():
    wf_set = _wf_set(["y ~ x", "y ~ x + date"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf_set.fit_backtests(_cv(_vintage_data()), metrics=metric_set(rmse), suppress_warnings=True)
    assert len(_future_predictor_warnings(caught)) == 1


def test_grouped_results_errors_default_and_old_pickle():
    import pickle

    r = BacktestResultsGrouped(results={}, group_col="g", groups=[])
    assert r.errors == {}
    # An object pickled before ``errors`` existed: drop it from the state.
    del r.__dict__["errors"]
    blob = pickle.dumps(r)
    first, second = pickle.loads(blob), pickle.loads(blob)
    assert first.errors == {} and second.errors == {}
    first.errors[("wf", "g1")] = "boom"
    assert second.errors == {}  # each unpickled object owns its dict


def _all_failed_user(caught):
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "backtest fit(s) failed" in str(w.message)
    ]


def _on_all_failed_future(caught):
    return [
        w
        for w in caught
        if issubclass(w.category, FutureWarning) and "on_all_failed" in str(w.message)
    ]


def test_total_failure_warning_names_known_in_advance():
    wf_set = _wf_set(["y ~ x"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf_set.fit_backtests(_cv(_vintage_data()), metrics=metric_set(rmse))
    hits = _all_failed_user(caught)
    assert len(hits) == 1
    msg = str(hits[0].message)
    assert "known_in_advance" in msg and "persistence" in msg


def test_on_all_failed_default_adds_one_future_warning():
    wf_set = _wf_set(["y ~ x"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wf_set.fit_backtests(_cv(_vintage_data()), metrics=metric_set(rmse))
    assert len(res.errors) == 1
    assert len(_all_failed_user(caught)) == 1
    assert len(_on_all_failed_future(caught)) == 1
    # FutureWarning is not a UserWarning, so the legacy count stays at one.
    assert len(_future_predictor_warnings(caught)) == 1


def test_on_all_failed_warn_has_no_future_warning():
    wf_set = _wf_set(["y ~ x"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wf_set.fit_backtests(
            _cv(_vintage_data()), metrics=metric_set(rmse), on_all_failed="warn"
        )
    assert res.errors
    assert len(_all_failed_user(caught)) == 1
    assert _on_all_failed_future(caught) == []


def test_on_all_failed_raise_pooled_and_grouped():
    wf_set = _wf_set(["y ~ x", "y ~ x + date"])
    with pytest.raises(ValueError, match="All 2 backtest fit") as exc:
        wf_set.fit_backtests(_cv(_vintage_data()), metrics=metric_set(rmse), on_all_failed="raise")
    assert "known_in_advance" in str(exc.value) and "persistence" in str(exc.value)
    data = _vintage_data(groups=["A", "B"])
    with pytest.raises(ValueError, match="known_in_advance"):
        _wf_set(["y ~ x"]).fit_backtests_grouped(
            _cv(data, group_by="grp"),
            group_col="grp",
            metrics=metric_set(rmse),
            on_all_failed="raise",
        )


def test_on_all_failed_invalid_value_raises_before_fitting():
    with pytest.raises(ValueError, match="on_all_failed"):
        _wf_set(["y ~ x"]).fit_backtests(
            _cv(_vintage_data()), metrics=metric_set(rmse), on_all_failed="boom"
        )
    with pytest.raises(ValueError, match="on_all_failed"):
        _wf_set(["y ~ x"]).fit_backtests_grouped(
            _cv(_vintage_data(groups=["A"]), group_by="grp"),
            group_col="grp",
            on_all_failed="boom",
        )


def test_success_path_emits_no_warning_with_suppress_warnings():
    """Dashboard call shape (asof_signal_service.py): success stays warning-free."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _wf_set(["y ~ x"]).fit_backtests(
            _cv(_vintage_data(), future_predictors="persistence"),
            metrics=metric_set(rmse),
            suppress_warnings=True,
        )
    assert res.results and not res.errors
    assert caught == []


def test_partial_failure_never_raises_with_on_all_failed_raise():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _wf_set(["y ~ x", "y ~ no_such_column"]).fit_backtests(
            _cv(_vintage_data(), future_predictors="persistence"),
            metrics=metric_set(rmse),
            on_all_failed="raise",
        )
    assert len(res.results) == 1 and len(res.errors) == 1
    assert _on_all_failed_future(caught) == []
