"""Per-group (nested) ensembles over NestedWorkflowFit members
(modeltime.ensemble ``ensemble_nested_average`` / ``ensemble_nested_weighted``
parity, gap 4).

All members are real ``Workflow.fit_nested`` fits on seeded synthetic panels.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg, decision_tree, exp_smoothing, linear_reg
from py_stacks.stacks import NestedEnsemble
from py_workflows import workflow

warnings.filterwarnings("ignore", message="No frequency information")


def _panel(seed=0, n_train=80, n_test=30):
    """Group A is linear in x (linear_reg wins); group B is a step function
    of x (decision_tree wins)."""
    rng = np.random.default_rng(seed)
    frames = []
    n = n_train + n_test
    for g in ("A", "B"):
        x = rng.uniform(-3, 3, n)
        if g == "A":
            y = 1.5 * x + rng.normal(0, 0.2, n)
        else:
            y = np.where(x > 0, 6.0, -6.0) + np.where(np.abs(x) > 2, 4.0, 0.0)
            y = y + rng.normal(0, 0.2, n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2022-01-01", periods=n, freq="D"),
                    "store": g,
                    "x": x,
                    "y": y,
                    "split": ["train"] * n_train + ["test"] * n_test,
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    train = df[df["split"] == "train"].drop(columns="split").reset_index(drop=True)
    test = df[df["split"] == "test"].drop(columns="split").reset_index(drop=True)
    return train, test


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def members(panel):
    train, _ = panel
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin = workflow().add_formula("y ~ x").add_model(linear_reg()).fit_nested(train, "store")
        tree = (
            workflow()
            .add_formula("y ~ x")
            .add_model(decision_tree(tree_depth=4).set_mode("regression"))
            .fit_nested(train, "store")
        )
    return {"lin": lin, "tree": tree}


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


class TestNestedAverage:
    def test_mean_equals_per_group_member_mean(self, members, panel):
        _, test = panel
        # Shuffle rows so alignment back to new_data order is exercised.
        shuffled = test.sample(frac=1.0, random_state=3).reset_index(drop=True)
        ens = NestedEnsemble(models=members, type="average")
        out = ens.predict(shuffled)
        assert "store" in out.columns and ".pred" in out.columns
        assert len(out) == len(shuffled)
        assert (out["store"].values == shuffled["store"].values).all()
        for g in ("A", "B"):
            rows = shuffled[shuffled["store"] == g].reset_index(drop=True)
            fl = members["lin"].get_group_fit(g).predict(rows.drop(columns="store"))[".pred"]
            ft = members["tree"].get_group_fit(g).predict(rows.drop(columns="store"))[".pred"]
            got = out.loc[out["store"] == g, ".pred"].to_numpy()
            np.testing.assert_allclose(got, (fl.values + ft.values) / 2.0)

    def test_median_matches_numpy_median(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(models=members, type="average", average="median")
        out = ens.predict(test)
        pl = members["lin"].predict(test)
        pt = members["tree"].predict(test)
        exp = np.median(np.vstack([pl[".pred"].values, pt[".pred"].values]), axis=0)
        # member outputs come back grouped in fit order == test order here
        np.testing.assert_allclose(out[".pred"].values, exp)

    def test_average_weights_are_equal(self, members):
        w = NestedEnsemble(models=members).get_model_weights()
        assert set(w.columns) >= {"store", "model", "weight"}
        assert np.allclose(w["weight"], 0.5)

    def test_validation(self, members, panel):
        with pytest.raises(ValueError, match="type"):
            NestedEnsemble(models=members, type="stack")
        with pytest.raises(ValueError, match="average"):
            NestedEnsemble(models=members, average="mode")
        with pytest.raises(ValueError, match="At least one"):
            NestedEnsemble(models={})
        with pytest.raises(TypeError, match="NestedWorkflowFit"):
            NestedEnsemble(models={"a": object()})
        other = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg())
            .fit_nested(panel[0].rename(columns={"store": "shop"}), "shop")
        )
        with pytest.raises(ValueError, match="group column"):
            NestedEnsemble(models={"lin": members["lin"], "other": other})


class TestNestedWeighted:
    def test_top1_picks_better_model_per_group(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(
            models=members, type="weighted", test_data=test, metric="rmse", model_id_sel=1
        )
        w = ens.get_model_weights().set_index(["store", "model"])["weight"]
        assert w[("A", "lin")] == 1.0 and w[("A", "tree")] == 0.0
        assert w[("B", "tree")] == 1.0 and w[("B", "lin")] == 0.0
        out = ens.predict(test)
        for g, best in (("A", "lin"), ("B", "tree")):
            rows = test[test["store"] == g].reset_index(drop=True)
            exp = members[best].get_group_fit(g).predict(rows.drop(columns="store"))[".pred"]
            np.testing.assert_allclose(out.loc[out["store"] == g, ".pred"].values, exp.values)
        # The weighted ensemble beats the plain average in every group.
        avg = NestedEnsemble(models=members).predict(test)
        for g in ("A", "B"):
            m = test["store"] == g
            assert _rmse(out.loc[m, ".pred"], test.loc[m, "y"]) < _rmse(
                avg.loc[m, ".pred"], test.loc[m, "y"]
            )

    def test_rank_loadings(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(models=members, type="weighted", test_data=test, loadings=[3, 1])
        w = ens.get_model_weights().set_index(["store", "model"])
        assert w.loc[("A", "lin"), "rank"] == 1 and w.loc[("B", "tree"), "rank"] == 1
        assert w.loc[("A", "lin"), "weight"] == pytest.approx(0.75)
        assert w.loc[("A", "tree"), "weight"] == pytest.approx(0.25)
        assert w.loc[("B", "tree"), "weight"] == pytest.approx(0.75)

    def test_default_loadings_are_descending_ranks(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(models=members, type="weighted", test_data=test)
        w = ens.get_model_weights().set_index(["store", "model"])["weight"]
        # k=2 -> loadings (2, 1) scaled to (2/3, 1/3)
        assert w[("A", "lin")] == pytest.approx(2 / 3)
        assert w[("B", "lin")] == pytest.approx(1 / 3)

    def test_maximize_metric(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(
            models=members, type="weighted", test_data=test, metric="r_squared", model_id_sel=1
        )
        w = ens.get_model_weights().set_index(["store", "model"])["weight"]
        assert w[("A", "lin")] == 1.0 and w[("B", "tree")] == 1.0

    def test_uses_member_evaluate_data_when_test_data_omitted(self, panel):
        train, test = panel
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lin = (
                workflow()
                .add_formula("y ~ x")
                .add_model(linear_reg())
                .fit_nested(train, "store")
                .evaluate(test)
            )
            tree = (
                workflow()
                .add_formula("y ~ x")
                .add_model(decision_tree(tree_depth=4).set_mode("regression"))
                .fit_nested(train, "store")
                .evaluate(test)
            )
        ens = NestedEnsemble(models={"lin": lin, "tree": tree}, type="weighted", model_id_sel=1)
        w = ens.get_model_weights().set_index(["store", "model"])["weight"]
        assert w[("A", "lin")] == 1.0 and w[("B", "tree")] == 1.0

    def test_weighted_validation(self, members, panel):
        _, test = panel
        with pytest.raises(ValueError, match="test_data"):
            NestedEnsemble(models=members, type="weighted")
        with pytest.raises(ValueError, match="metric"):
            NestedEnsemble(models=members, type="weighted", test_data=test, metric="auc")
        with pytest.raises(ValueError, match="loadings"):
            NestedEnsemble(models=members, type="weighted", test_data=test, loadings=[1, 1, 1])
        with pytest.raises(ValueError, match="model_id_sel"):
            NestedEnsemble(models=members, type="weighted", test_data=test, model_id_sel=0)
        with pytest.raises(ValueError, match="loadings"):
            NestedEnsemble(models=members, type="weighted", test_data=test, loadings=[1, -1])


class TestAccuracyTable:
    def test_per_group_accuracy(self, members, panel):
        _, test = panel
        ens = NestedEnsemble(models=members, type="weighted", test_data=test, model_id_sel=1)
        acc = ens.accuracy()
        assert list(acc.columns[:2]) == ["store", "model"]
        assert {"rmse", "mae", "mape", "smape", "r_squared", "n"}.issubset(acc.columns)
        assert set(acc["model"]) == {"lin", "tree", "ensemble"}
        assert len(acc) == 6
        a = acc.set_index(["store", "model"])
        rows = test[test["store"] == "A"].reset_index(drop=True)
        pl = members["lin"].get_group_fit("A").predict(rows.drop(columns="store"))[".pred"]
        assert a.loc[("A", "lin"), "rmse"] == pytest.approx(_rmse(pl, rows["y"]))
        assert a.loc[("A", "lin"), "n"] == 30
        assert a.loc[("B", "ensemble"), "rmse"] == pytest.approx(a.loc[("B", "tree"), "rmse"])

    def test_accuracy_on_new_data_and_submodels_flag(self, members, panel):
        train, _ = panel
        ens = NestedEnsemble(models=members)
        acc = ens.accuracy(train, keep_submodels=False)
        assert set(acc["model"]) == {"ensemble"}
        assert set(acc["store"]) == {"A", "B"}
        with pytest.raises(ValueError, match="data"):
            ens.accuracy()


@pytest.fixture(scope="module")
def ts_panel():
    rng = np.random.default_rng(11)
    frames = []
    for g, level in (("A", 10.0), ("B", 50.0)):
        n = 100
        t = np.arange(n)
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2021-01-01", periods=n, freq="D"),
                    "store": g,
                    "y": level + 0.1 * t + np.sin(t / 7 * 2 * np.pi) + rng.normal(0, 0.3, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


class TestNestedForecast:
    def test_forecast_keeps_group_and_dates(self, ts_panel):
        train = ts_panel.groupby("store").head(80).reset_index(drop=True)
        test = ts_panel.groupby("store").tail(20).reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = (
                workflow()
                .add_formula("y ~ date")
                .add_model(
                    arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0)
                )
                .fit_nested(train, "store")
            )
            e = (
                workflow()
                .add_formula("y ~ date")
                .add_model(exp_smoothing(trend="additive"))
                .fit_nested(train, "store")
            )
            ens = NestedEnsemble(models={"arima": a, "ets": e}, type="weighted", test_data=test)
            fc = ens.forecast(h=6, alpha=0.1)
            fa = a.forecast(horizon=6)
            fe = e.forecast(horizon=6)
        assert len(fc) == 12
        assert {"date", "store", ".pred", ".pred_lower", ".pred_upper"}.issubset(fc.columns)
        w = ens.get_model_weights().set_index(["store", "model"])["weight"]
        for g in ("A", "B"):
            got = fc[fc["store"] == g]
            assert len(got) == 6
            assert pd.Timestamp(got["date"].iloc[0]) == pd.Timestamp("2021-03-22")
            exp = (
                w[(g, "arima")] * fa.loc[fa["store"] == g, ".pred"].values
                + w[(g, "ets")] * fe.loc[fe["store"] == g, ".pred"].values
            )
            np.testing.assert_allclose(got[".pred"].values, exp)
            assert (got[".pred_upper"] > got[".pred_lower"]).all()
        # Per-group interval widths differ (group-specific calibration residuals).
        wa = (fc[fc.store == "A"][".pred_upper"] - fc[fc.store == "A"][".pred_lower"]).iloc[0]
        wb = (fc[fc.store == "B"][".pred_upper"] - fc[fc.store == "B"][".pred_lower"]).iloc[0]
        assert wa != pytest.approx(wb)
