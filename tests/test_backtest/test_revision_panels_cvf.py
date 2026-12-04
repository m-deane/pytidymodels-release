"""A2-02 / A2-04: compare_vintage_vs_final accepts fit_resamples; revision helpers take group_by.

Spec: .claude/specs/revision-panels-and-cvf/spec.md
"""

import numpy as np
import pandas as pd
import pytest

from py_backtest import BacktestResults, VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_yardstick import mae, metric_set, rmse


def _panel(n_dates=48, groups=("A", "B"), n_vint=3):
    """Per (group, date) revision = (group_index + 1) * 10 + date_index (closed form)."""
    rows = []
    dates = pd.date_range("2023-01-01", periods=n_dates, freq="D")
    for gi, g in enumerate(groups):
        for k, d in enumerate(dates):
            first, rev = 100.0 + 1000 * gi + k, (gi + 1) * 10 + k
            for v in range(n_vint):
                rows.append(
                    {
                        "group": g,
                        "date": d,
                        "as_of_date": d + pd.Timedelta(days=7 * (v + 1)),
                        "y": first + rev * v / (n_vint - 1),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def bt_and_fr():
    rng = np.random.RandomState(42)
    n = 200
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1, x2 = rng.randn(n), rng.randn(n)
    final = pd.DataFrame(
        {"date": dates, "x1": x1, "x2": x2, "y": 2 * x1 + 1.5 * x2 + rng.randn(n) * 0.5}
    )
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
        data=vint,
        as_of_col="as_of_date",
        date_col="date",
        initial="60 days",
        assess="20 days",
        skip="10 days",
        slice_limit=3,
        future_predictors="first_release",
    )
    bt = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))
    fr = wf_set.fit_resamples(vfold_cv(final, v=3), metrics=metric_set(rmse, mae))
    return bt, fr


class TestCompareVintageVsFinalAcceptsFitResamples:
    def test_fit_resamples_result_is_averaged_per_workflow(self, bt_and_fr):
        bt, fr = bt_and_fr
        out = bt.compare_vintage_vs_final("rmse", final_results=fr)
        raw = fr.collect_metrics(summarize=False)
        exp = raw[raw["metric"] == "rmse"].groupby("wflow_id")["value"].mean()
        got = out.set_index("wflow_id")["final_rmse"]
        assert set(got.index) == {"simple", "full"}
        for w in exp.index:
            assert got[w] == pytest.approx(exp[w])
        assert (out["revision_impact"] == out["final_rmse"] - out["vintage_rmse"]).all()

    def test_backtest_results_still_accepted(self, bt_and_fr):
        bt, _ = bt_and_fr
        out = bt.compare_vintage_vs_final("rmse", final_results=bt)
        assert (out["revision_impact"].abs() < 1e-12).all()

    @pytest.mark.parametrize("bad", [[1, 2, 3], {"a": 1}, "nope", 5])
    def test_unusable_type_raises_typeerror(self, bt_and_fr, bad):
        bt, _ = bt_and_fr
        with pytest.raises(TypeError, match="final_results"):
            bt.compare_vintage_vs_final("rmse", final_results=bad)


class TestRevisionHelpersGroupBy:
    def test_analyze_keeps_every_group_date_key(self):
        r = BacktestResults({}).analyze_revision_magnitude(
            vintage_data=_panel(), value_cols=["y"], group_by="group"
        )
        assert len(r) == 96 and "group" in r.columns
        for gi, g in enumerate(["A", "B"]):
            sub = r[r["group"] == g].sort_values("date")
            assert np.allclose(sub["revision"].values, [(gi + 1) * 10 + k for k in range(48)])
        r2 = BacktestResults({}).analyze_revision_magnitude(
            vintage_data=_panel(), value_cols=["y"], group_by=["group"]
        )
        assert len(r2) == 96

    def test_default_unchanged_for_single_series(self):
        one = _panel()
        one = one[one["group"] == "A"].drop(columns="group")
        r = BacktestResults({}).analyze_revision_magnitude(vintage_data=one, value_cols=["y"])
        assert list(r.columns) == [
            "date",
            "column",
            "first_value",
            "final_value",
            "revision",
            "revision_pct",
            "n_revisions",
            "revision_std",
        ]
        assert np.allclose(r["revision"].values, [10 + k for k in range(48)])
        o = BacktestResults({}).detect_revision_outliers(vintage_data=one, value_cols=["y"])
        assert list(o.columns) == [
            "date",
            "column",
            "revision",
            "revision_pct",
            "zscore",
            "is_outlier",
        ]

    def test_missing_group_column_raises(self):
        with pytest.raises(ValueError, match="nope"):
            BacktestResults({}).analyze_revision_magnitude(
                vintage_data=_panel(), value_cols=["y"], group_by="nope"
            )

    def test_outliers_scored_within_group(self):
        df = _panel()
        d20 = pd.Timestamp("2023-01-01") + pd.Timedelta(days=20)
        m = (df["group"] == "A") & (df["date"] == d20)
        df.loc[m & (df["as_of_date"] == df[m]["as_of_date"].max()), "y"] += 5000.0
        mb = df["group"] == "B"
        base = df[mb].groupby("date")["y"].transform("first")
        df.loc[mb, "y"] = base + (df.loc[mb, "y"] - base) * 100.0
        for method in ("zscore", "iqr"):
            o = BacktestResults({}).detect_revision_outliers(
                vintage_data=df, value_cols=["y"], group_by="group", method=method
            )
            assert len(o) == 96 and "group" in o.columns
        o = BacktestResults({}).detect_revision_outliers(
            vintage_data=df, value_cols=["y"], threshold=3.0, group_by="group"
        )
        a = o[o["is_outlier"] & (o["group"] == "A")]
        assert list(pd.to_datetime(a["date"])) == [d20]
