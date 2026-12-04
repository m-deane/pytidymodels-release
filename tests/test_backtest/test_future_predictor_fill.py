"""Fill modes for VintageCV(future_predictors=...): "persistence" and callables.

Strict mode blanks every column outside the key, as-of and outcome columns for
test keys with no revision published by the vintage date. The fill modes
replace only those blanked values, using nothing but the fold's training frame.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV
from py_backtest.vintage_split import VintageRSplit, VintageSplit
from py_parsnip import linear_reg
from py_workflows.workflow import Workflow
from py_workflowsets import WorkflowSet
from py_yardstick import metric_set, rmse

VINTAGE_DATE = pd.Timestamp("2023-01-12")


def _frame(groups=(None,), n=20, lags=(0, 10)):
    """Two releases per date; releases dated after day 12 are unpublished at VINTAGE_DATE."""
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    rows = []
    for g_i, g in enumerate(groups):
        for i, d in enumerate(dates):
            for k, lag in enumerate(lags):
                row = {
                    "date": d,
                    "as_of_date": d + timedelta(days=lag),
                    "x": 1000.0 * (g_i + 1) + 10.0 * i + k,
                    "month": float(d.month),
                    "y": 5.0 * (g_i + 1) + i + 0.1 * k,
                }
                if g is not None:
                    row["grp"] = g
                rows.append(row)
    return pd.DataFrame(rows)


def _split(
    data,
    future_predictors,
    group_by=None,
    vintage_date=VINTAGE_DATE,
    train=("2023-01-01", "2023-01-12"),
    test=("2023-01-10", "2023-01-16"),
):
    vs = VintageSplit(
        data=data,
        in_id=np.array([]),
        out_id=np.array([]),
        id="Vintage001",
        vintage_date=vintage_date,
        training_start=pd.Timestamp(train[0]),
        training_end=pd.Timestamp(train[1]),
        test_start=pd.Timestamp(test[0]),
        test_end=pd.Timestamp(test[1]),
        as_of_col="as_of_date",
        date_col="date",
        vintage_selection="latest",
        outcome_col="y",
        group_by=group_by,
        future_predictors=future_predictors,
    )
    return VintageRSplit(vs)


def test_callable_receives_only_training_and_keys():
    data = _frame()
    seen = {}

    def fill(train_frame, test_keys):
        seen["train"] = train_frame.copy()
        seen["keys"] = test_keys.copy()
        out = test_keys.copy()
        out["x"] = -1.0
        return out

    split = _split(data, fill)
    split.testing()

    pd.testing.assert_frame_equal(seen["train"], split.training())
    assert list(seen["keys"].columns) == ["date"]
    # Keys strict mode blanks: dates 2023-01-13..16 (earliest release after vintage).
    assert sorted(seen["keys"]["date"]) == list(pd.date_range("2023-01-13", "2023-01-16"))
    assert "y" not in seen["train"].columns or seen["train"]["date"].max() <= VINTAGE_DATE
    assert "as_of_date" not in seen["train"].columns
    # Every training value is a release published at or before the vintage date.
    allowed = set(
        data.loc[(data["as_of_date"] <= VINTAGE_DATE) & (data["date"] <= VINTAGE_DATE), "x"]
    )
    assert set(seen["train"]["x"]).issubset(allowed)
    # The keys frame is a copy: mutating it does not touch the source data.
    seen["keys"]["date"] = pd.Timestamp("1999-01-01")
    assert data["date"].min() == pd.Timestamp("2023-01-01")


def test_callable_output_is_validated():
    data = _frame()

    def run(mutate):
        def fill(train_frame, test_keys):
            return mutate(test_keys.copy())

        return _split(data, fill).testing()

    def ok(keys):
        keys["x"] = 1.0
        return keys

    out = run(ok)
    assert (out.loc[out["date"] > VINTAGE_DATE, "x"] == 1.0).all()

    def extra_key(keys):
        keys["x"] = 1.0
        extra = keys.iloc[[0]].copy()
        extra["date"] = pd.Timestamp("2030-01-01")
        return pd.concat([keys, extra], ignore_index=True)

    def missing_key(keys):
        keys["x"] = 1.0
        return keys.iloc[1:]

    def duplicated_key(keys):
        keys["x"] = 1.0
        return pd.concat([keys, keys.iloc[[0]]], ignore_index=True)

    def with_outcome(keys):
        keys["y"] = 0.0
        return keys

    def with_as_of(keys):
        keys["as_of_date"] = VINTAGE_DATE
        return keys

    def unknown_col(keys):
        keys["not_a_column"] = 1.0
        return keys

    for bad in (extra_key, missing_key, duplicated_key, with_outcome, with_as_of, unknown_col):
        with pytest.raises(ValueError):
            run(bad)

    with pytest.raises(ValueError):
        _split(data, lambda t, k: None).testing()

    data = _frame()
    for bad in ("nope", 3, None):
        with pytest.raises(ValueError) as exc:
            VintageCV(
                data,
                as_of_col="as_of_date",
                date_column="date",
                initial=10,
                assess=3,
                future_predictors=bad,
            )
        msg = str(exc.value)
        for name in ("unavailable", "first_release", "persistence", "callable"):
            assert name in msg
        with pytest.raises(ValueError):
            _split(data, bad)


def test_published_keys_never_overwritten():
    data = _frame()

    def sentinel(train_frame, test_keys):
        out = test_keys.copy()
        out["x"] = -999.0
        out["month"] = -999.0
        return out

    strict = _split(data, "unavailable").testing()
    published = strict["date"] <= VINTAGE_DATE
    assert published.sum() == 3  # 2023-01-10..12
    assert strict.loc[published, "x"].notna().all()

    for fill in ("persistence", sentinel):
        filled = _split(data, fill).testing()
        pd.testing.assert_frame_equal(
            strict.loc[published].reset_index(drop=True),
            filled.loc[published].reset_index(drop=True),
        )
        assert (filled.loc[~published, "x"] != strict.loc[~published, "x"]).all()
        assert filled.loc[~published, "x"].notna().all()
        # Outcome still comes from the final revision, never from the fill.
        pd.testing.assert_series_equal(strict["y"], filled["y"])


def test_persistence_last_non_null_per_group():
    data = _frame(groups=("A", "B"))
    # NaN on the last training date for group A in every release; group B intact.
    last = data["date"] == VINTAGE_DATE
    data.loc[last & (data["grp"] == "A"), "x"] = np.nan

    split = _split(data, "persistence", group_by="grp")
    train = split.training()
    test = split.testing()

    for g in ("A", "B"):
        tr = train[train["grp"] == g].sort_values("date")
        expected = tr["x"].dropna().iloc[-1]
        got = test[(test["grp"] == g) & (test["date"] > VINTAGE_DATE)]
        assert len(got) == 4
        assert (got["x"] == expected).all()
    a_train = train[train["grp"] == "A"].sort_values("date")
    assert np.isnan(a_train["x"].iloc[-1])
    assert a_train["x"].dropna().iloc[-1] == a_train["x"].iloc[-2]
    # The two groups fill with different values (not a pooled last value).
    a_fill = test[(test["grp"] == "A") & (test["date"] > VINTAGE_DATE)]["x"].iloc[0]
    b_fill = test[(test["grp"] == "B") & (test["date"] > VINTAGE_DATE)]["x"].iloc[0]
    assert a_fill != b_fill
    # Calendar column is filled too, not left NaN.
    fut = test["date"] > VINTAGE_DATE
    assert test.loc[fut, "month"].notna().all()

    # group_by unset: a single-series group label blanked by strict mode is
    # filled like any other column.
    single = _frame()
    single["series"] = "only"
    strict = _split(single, "unavailable").testing()
    filled = _split(single, "persistence").testing()
    assert strict.loc[strict["date"] > VINTAGE_DATE, "series"].isna().all()
    assert (filled.loc[filled["date"] > VINTAGE_DATE, "series"] == "only").all()


def _backtest_data(groups):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    rows = []
    for g in groups:
        x = rng.normal(0, 1, len(dates))
        y = 2.0 * x + rng.normal(0, 0.1, len(dates))
        for i, d in enumerate(dates):
            for lag in (3, 6):
                rows.append(
                    {
                        "date": d,
                        "as_of_date": d + timedelta(days=lag),
                        "x": x[i],
                        "y": y[i],
                        "grp": g,
                    }
                )
    return pd.DataFrame(rows)


def test_persistence_backtest_scores():
    wf = Workflow().add_formula("y ~ x").add_model(linear_reg())
    wf_set = WorkflowSet.from_workflows([wf], ids=["lm"])
    metrics = metric_set(rmse)

    def cv(data, policy, group_by=None):
        return VintageCV(
            data,
            as_of_col="as_of_date",
            date_column="date",
            initial=15,
            assess=3,
            outcome_col="y",
            group_by=group_by,
            future_predictors=policy,
        )

    single = _backtest_data(["only"]).drop(columns="grp")
    strict = wf_set.fit_backtests(
        cv(single, "unavailable"), metrics=metrics, suppress_warnings=True
    )
    assert len(strict.collect_metrics()) == 0
    filled = wf_set.fit_backtests(cv(single, "persistence"), metrics=metrics)
    assert len(filled.collect_metrics()) > 0

    panel = _backtest_data(["A", "B"])
    strict_g = wf_set.fit_backtests_grouped(
        cv(panel, "unavailable", "grp"), group_col="grp", metrics=metrics
    )
    filled_g = wf_set.fit_backtests_grouped(
        cv(panel, "persistence", "grp"), group_col="grp", metrics=metrics
    )
    assert len(strict_g.collect_metrics()) == 0
    assert len(filled_g.collect_metrics()) > 0


@pytest.mark.parametrize(
    "fill", ["persistence", lambda train_frame, test_keys: train_frame.iloc[:0]]
)
def test_fill_modes_require_outcome_col(fill):
    data = _frame()
    with pytest.raises(ValueError, match="requires outcome_col"):
        VintageCV(
            data=data,
            as_of_col="as_of_date",
            date_column="date",
            initial="10 days",
            assess="3 days",
            skip="3 days",
            future_predictors=fill,
        )
    with pytest.raises(ValueError, match="requires outcome_col"):
        VintageSplit(
            data=data,
            in_id=np.array([]),
            out_id=np.array([]),
            id="V1",
            vintage_date=VINTAGE_DATE,
            training_start=pd.Timestamp("2023-01-01"),
            training_end=pd.Timestamp("2023-01-12"),
            test_start=pd.Timestamp("2023-01-10"),
            test_end=pd.Timestamp("2023-01-16"),
            as_of_col="as_of_date",
            date_col="date",
            vintage_selection="latest",
            future_predictors=fill,
        )
