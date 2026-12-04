"""tidy / glance / best_value / rank_results(type=) on the backtest result containers.

Oracle values are hand-computed. Backtest: workflow "a" rmse 1.0, 1.1, 1.2 (mean 1.1,
sd 0.1), workflow "b" 2.0, 2.1, 2.2 (mean 2.1); mae is base/2 + i*0.1; "c" failed to fit.
Grouped: group N uses those values, group S is shifted by +1.0.
"""

import inspect
import math

import pandas as pd
import pytest

from py_backtest.backtest_results import BacktestResults
from py_backtest.backtest_results_grouped import BacktestResultsGrouped

VINTAGES = list(pd.date_range("2023-01-01", periods=3, freq="MS"))
BASE = {"a": 1.0, "b": 2.0}
GROUP_SHIFT = {"N": 0.0, "S": 1.0}


def _folds(base):
    return [
        {
            "metrics": pd.DataFrame(
                {"metric": ["rmse", "mae"], "value": [base + i * 0.1, base / 2 + i * 0.1]}
            ),
            "vintage_info": {"vintage_date": v, "n_test_obs": 10, "forecast_horizon": 1},
        }
        for i, v in enumerate(VINTAGES)
    ]


@pytest.fixture
def bt():
    results = {w: {"folds": _folds(b)} for w, b in BASE.items()}
    return BacktestResults(results, errors={"c": "boom"}, date_column="obs_date")


@pytest.fixture
def grouped():
    results = {
        w: {
            "groups": {g: {"folds": _folds(b + s), "metrics": None} for g, s in GROUP_SHIFT.items()}
        }
        for w, b in BASE.items()
    }
    return BacktestResultsGrouped(
        results,
        group_col="region",
        groups=list(GROUP_SHIFT),
        errors={("c", "S"): "boom"},
        date_column="obs_date",
    )


class TestBacktestTidyGlance:
    def test_tidy_columns_rows_values(self, bt):
        t = bt.tidy()
        cols = ["wflow_id", "vintage_date", "metric", "value", "n_obs", "forecast_horizon"]
        assert list(t.columns) == cols
        assert len(t) == 2 * 3 * 2
        for w, b in BASE.items():
            for i, v in enumerate(VINTAGES):
                row = t[(t.wflow_id == w) & (t.vintage_date == v) & (t.metric == "rmse")]
                assert len(row) == 1
                assert row["value"].iloc[0] == pytest.approx(b + i * 0.1)
        assert "c" not in set(t.wflow_id)
        ref = bt.collect_metrics(by_vintage=True)[cols]
        pd.testing.assert_frame_equal(t, ref.reset_index(drop=True))

    def test_tidy_empty_results(self):
        t = BacktestResults({}, errors={"c": "boom"}).tidy()
        assert len(t) == 0 and "metric" in t.columns

    def test_glance_includes_failed_workflow(self, bt):
        g = bt.glance()
        assert list(g.columns) == ["wflow_id", "n_vintages", "n_errors", "date_col"]
        assert len(g) == 3
        g = g.set_index("wflow_id")
        assert (g.loc["a", "n_vintages"], g.loc["a", "n_errors"]) == (3, 0)
        assert (g.loc["b", "n_vintages"], g.loc["b", "n_errors"]) == (3, 0)
        assert (g.loc["c", "n_vintages"], g.loc["c", "n_errors"]) == (0, 1)
        assert set(g["date_col"]) == {"obs_date"}


class TestBestValue:
    def test_signature_and_type(self, bt):
        params = inspect.signature(BacktestResults.best_value).parameters
        assert list(params)[:3] == ["self", "metric", "maximize"]
        assert params["maximize"].default is None
        v = bt.best_value("rmse")
        assert type(v) is float and v == pytest.approx(1.1)

    def test_other_metric_and_direction(self, bt):
        assert bt.best_value("mae") == pytest.approx(0.6)
        assert bt.best_value("rmse", maximize=True) == pytest.approx(2.1)
        assert bt.best_value("rmse") == bt.rank_results("rmse", n=1)["mean_rmse"].iloc[0]

    def test_unknown_metric_raises(self, bt):
        with pytest.raises(ValueError):
            bt.best_value("nope")


class TestRankResultsType:
    def test_default_is_wide_and_unchanged(self, bt):
        assert inspect.signature(BacktestResults.rank_results).parameters["type"].default == "wide"
        wide = bt.rank_results("rmse")
        assert list(wide.columns) == ["rank", "wflow_id", "mean_rmse", "std_rmse", "n_vintages"]
        assert wide.equals(bt.rank_results("rmse", type="wide"))

    def test_long(self, bt):
        wide = bt.rank_results("rmse")
        lng = bt.rank_results("rmse", type="long")
        assert list(lng.columns) == ["rank", "wflow_id", "metric", "mean", "std_err", "n"]
        assert list(lng.wflow_id) == ["a", "b"] and list(lng["rank"]) == [1, 2]
        assert set(lng.metric) == {"rmse"}
        assert lng["mean"].tolist() == pytest.approx([1.1, 2.1])
        assert lng["std_err"].iloc[0] == pytest.approx(0.1 / math.sqrt(3))
        assert list(lng["n"]) == [3, 3]
        assert lng["mean"].iloc[0] == pytest.approx(wide["mean_rmse"].iloc[0])

    def test_long_n_truncates_and_maximize(self, bt):
        assert len(bt.rank_results("rmse", n=1, type="long")) == 1
        assert list(bt.rank_results("rmse", type="long", maximize=True).wflow_id) == ["b", "a"]

    def test_long_by_vintage(self, bt):
        bv = bt.rank_results("rmse", by_vintage=True, type="long")
        assert list(bv.columns) == ["rank", "wflow_id", "vintage_date", "metric", "value"]
        assert len(bv) == 2 * len(VINTAGES)
        assert set(bv.metric) == {"rmse"}

    @pytest.mark.parametrize("bad", ["tall", "LONG", None])
    def test_bad_type_raises(self, bt, bad):
        with pytest.raises(ValueError, match="long.*wide"):
            bt.rank_results("rmse", type=bad)

    def test_docstring_documents_long(self):
        doc = BacktestResults.rank_results.__doc__
        assert "long" in doc and "std_err" in doc


class TestGrouped:
    def test_tidy(self, grouped):
        t = grouped.tidy()
        assert list(t.columns) == ["region", "wflow_id", "vintage_date", "metric", "value", "n_obs"]
        assert len(t) == 2 * 2 * 3 * 2
        row = t[(t.region == "S") & (t.wflow_id == "b") & (t.metric == "rmse")]
        assert len(row) == 3 and row["value"].mean() == pytest.approx(3.1)

    def test_glance(self, grouped):
        g = grouped.glance()
        assert list(g.columns) == ["region", "wflow_id", "n_vintages", "n_errors", "date_col"]
        assert len(g) == 5
        fail = g[(g.wflow_id == "c") & (g.region == "S")]
        assert len(fail) == 1 and fail.n_errors.iloc[0] == 1 and fail.n_vintages.iloc[0] == 0
        ok = g[g.wflow_id != "c"]
        assert set(ok.n_vintages) == {3} and set(ok.n_errors) == {0}

    def test_rank_wide_default_unchanged(self, grouped):
        assert (
            inspect.signature(BacktestResultsGrouped.rank_results).parameters["type"].default
            == "wide"
        )
        wide = grouped.rank_results("rmse")
        assert list(wide.columns) == ["rank", "wflow_id", "mean_rmse", "std_rmse"]
        assert wide["mean_rmse"].tolist() == pytest.approx([1.6, 2.6])

    def test_rank_long_overall(self, grouped):
        lng = grouped.rank_results("rmse", type="long")
        assert list(lng.columns) == ["rank", "wflow_id", "metric", "mean", "std_err", "n"]
        assert list(lng.wflow_id) == ["a", "b"]
        assert lng["mean"].iloc[0] == pytest.approx(1.6)
        assert lng["std_err"].iloc[0] == pytest.approx(math.sqrt(0.5) / math.sqrt(2))
        assert list(lng["n"]) == [2, 2]
        assert list(grouped.rank_results("rmse", type="long", maximize=True).wflow_id) == ["b", "a"]

    def test_rank_long_by_group(self, grouped):
        bg = grouped.rank_results("rmse", by_group=True, type="long")
        assert list(bg.columns) == ["rank", "region", "wflow_id", "metric", "mean", "std_err", "n"]
        s = bg[(bg.region == "S") & (bg.wflow_id == "a")]
        assert len(s) == 1 and s["mean"].iloc[0] == pytest.approx(2.1)
        assert s["std_err"].iloc[0] == pytest.approx(0.1 / math.sqrt(3))
        assert s["n"].iloc[0] == 3
        assert set(bg.groupby("region")["rank"].min()) == {1}

    def test_rank_long_unknown_metric_and_bad_type(self, grouped):
        with pytest.raises(ValueError):
            grouped.rank_results("nope", type="long")
        with pytest.raises(ValueError, match="long.*wide"):
            grouped.rank_results("rmse", type="tall")
