"""Stacking with an arbitrary / CV-tuned parsnip meta-learner, plus
BlendedStack.forecast(h) and BlendedStack.refit(data)
(modeltime.ensemble ``ensemble_model_spec`` parity, gap 12).

All members and meta-learners are real fits on seeded synthetic data.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_reg, decision_tree, exp_smoothing, linear_reg, rand_forest
from py_stacks import BlendedStack, stacks
from py_workflows import workflow

warnings.filterwarnings("ignore", message="No frequency information")

# Default (ElasticNet) blend output on the seeded data below, captured on the
# code BEFORE the meta_learner= change. The default path must not move.
_SNAPSHOT_COEF = [0.9581841919, 0.026737617]
_SNAPSHOT_INTERCEPT = -0.008030033578346418
_SNAPSHOT_PRED = [
    -0.763359560093,
    2.401674443717,
    -0.744981160175,
    1.429407342456,
    -1.849740386085,
    -0.466858258682,
    -2.016204717206,
    -0.808084589872,
]


def _reg_data():
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 + np.sin(3 * x2) + rng.normal(scale=0.3, size=n)
    d = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    return d.iloc[:100].reset_index(drop=True), d.iloc[100:].reset_index(drop=True)


def _build_stack(train):
    specs = {"lin": linear_reg(), "tree": decision_tree(tree_depth=3).set_mode("regression")}
    folds = np.array_split(np.arange(len(train)), 5)
    st = stacks()
    for name, spec in specs.items():
        rows = []
        for k, idx in enumerate(folds):
            tr = train.drop(index=idx)
            f = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(tr)
            p = f.predict(train.iloc[idx])[".pred"].values
            rows.append(pd.DataFrame({".pred": p, "actual": train["y"].values[idx], ".fold": k}))
        full = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train)
        st.add_candidates(pd.concat(rows, ignore_index=True), name=name, fitted_models={name: full})
    return st


@pytest.fixture(scope="module")
def reg_split():
    return _reg_data()


class TestDefaultUnchanged:
    def test_default_blend_matches_pre_change_snapshot(self, reg_split):
        train, test = reg_split
        bl = _build_stack(train).blend_predictions()
        np.testing.assert_allclose(bl.meta_learner.coef_, _SNAPSHOT_COEF, atol=1e-8)
        assert bl.meta_learner.intercept_ == pytest.approx(_SNAPSHOT_INTERCEPT, abs=1e-9)
        np.testing.assert_allclose(
            bl.predict(test)[".pred"].values[:8], _SNAPSHOT_PRED, rtol=1e-7, atol=1e-9
        )

    def test_default_meta_learner_is_elasticnet(self, reg_split):
        from sklearn.linear_model import ElasticNet

        bl = _build_stack(reg_split[0]).blend_predictions()
        assert isinstance(bl.meta_learner, ElasticNet)
        assert bl.tuning_results is None


class TestParsnipMetaLearner:
    def test_linear_reg_meta_learner(self, reg_split):
        train, test = reg_split
        st = _build_stack(train)
        bl = st.blend_predictions(meta_learner=linear_reg())
        pred = bl.predict(test)
        assert list(pred.columns) == [".pred"]
        assert len(pred) == len(test)
        # Reproduce with a direct OLS on the same meta-features.
        meta_X, meta_y, _ = st._prepare_meta_features()
        A = np.column_stack([np.ones(len(meta_X)), meta_X.values])
        beta = np.linalg.lstsq(A, meta_y.values, rcond=None)[0]
        member = np.column_stack(
            [bl.member_models[n].predict(test)[".pred"].values for n in bl.meta_columns]
        )
        np.testing.assert_allclose(pred[".pred"].values, beta[0] + member @ beta[1:], rtol=1e-6)
        w = bl.get_model_weights()
        assert set(w["model"]) == {"lin", "tree", "(Intercept)"}
        lin_w = float(w.loc[w["model"] == "lin", "weight"].iloc[0])
        assert lin_w == pytest.approx(beta[1], rel=1e-6)

    def test_linear_meta_learner_metrics_and_comparison(self, reg_split):
        bl = _build_stack(reg_split[0]).blend_predictions(meta_learner=linear_reg())
        with pytest.warns(UserWarning):
            m = bl.get_metrics()
        assert set(m["metric"]) == {"rmse", "mae", "r_squared"}
        with pytest.warns(UserWarning):
            comp = bl.compare_to_candidates()
        assert "Ensemble" in set(comp["model"])

    def test_nonlinear_meta_learner_has_no_weights(self, reg_split):
        train, test = reg_split
        bl = _build_stack(train).blend_predictions(
            meta_learner=rand_forest(trees=30).set_mode("regression")
        )
        assert len(bl.predict(test)) == len(test)
        with pytest.raises(ValueError, match="no linear blend weights"):
            bl.get_model_weights()

    def test_rejects_non_modelspec(self, reg_split):
        st = _build_stack(reg_split[0])
        with pytest.raises(TypeError, match="ModelSpec"):
            st.blend_predictions(meta_learner="xgboost")

    def test_grid_requires_modelspec(self, reg_split):
        st = _build_stack(reg_split[0])
        with pytest.raises(ValueError, match="grid"):
            st.blend_predictions(grid={"penalty": [0.1]})


class TestTunedMetaLearner:
    @pytest.mark.parametrize("resamples", ["vfold", "time_series"])
    def test_grid_tuning_selects_best(self, reg_split, resamples):
        train, test = reg_split
        grid = {"penalty": [0.0001, 5.0], "mixture": [1.0]}
        bl = _build_stack(train).blend_predictions(
            meta_learner=linear_reg(), grid=grid, resamples=resamples, v=4
        )
        tr = bl.tuning_results
        assert list(tr.columns[:2]) == ["penalty", "mixture"]
        assert {"mean", "std_err", "n"}.issubset(tr.columns)
        assert len(tr) == 2
        assert (tr["n"] == 4).all()
        # Heavy lasso shrinks every weight to ~0 and is much worse on CV.
        best = tr.sort_values("mean").iloc[0]
        assert best["penalty"] == pytest.approx(0.0001)
        assert bl.best_params == {"penalty": 0.0001, "mixture": 1.0}
        assert bl.meta_learner.spec.args["penalty"] == pytest.approx(0.0001)
        assert len(bl.predict(test)) == len(test)

    def test_explicit_splits_and_dataframe_grid(self, reg_split):
        train, _ = reg_split
        idx = np.arange(100)
        splits = [(idx[:60], idx[60:80]), (idx[:80], idx[80:])]
        grid = pd.DataFrame({"tree_depth": [1, 4]})
        bl = _build_stack(train).blend_predictions(
            meta_learner=decision_tree().set_mode("regression"), grid=grid, resamples=splits
        )
        assert len(bl.tuning_results) == 2
        assert (bl.tuning_results["n"] == 2).all()
        assert bl.best_params["tree_depth"] in (1, 4)

    def test_bad_resamples(self, reg_split):
        st = _build_stack(reg_split[0])
        with pytest.raises(ValueError, match="resamples"):
            st.blend_predictions(meta_learner=linear_reg(), grid={"penalty": [0.1]}, resamples="x")


# ---------------------------------------------------------------------------
# forecast / refit
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def ts_series():
    rng = np.random.default_rng(7)
    n = 140
    t = np.arange(n)
    df = pd.DataFrame({"date": pd.date_range("2021-01-01", periods=n, freq="D")})
    df["y"] = 20 + 0.05 * t + np.sin(t / 7 * 2 * np.pi) + rng.normal(0, 0.4, n)
    return df


def _ts_specs():
    return {
        "arima": arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0),
        "ets": exp_smoothing(trend="additive"),
    }


@pytest.fixture(scope="module")
def ts_stack(ts_series):
    train = ts_series.iloc[:100].reset_index(drop=True)
    # Rolling-origin OOF predictions for the meta-learner.
    origins = [60, 70, 80, 90]
    st = stacks()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, spec in _ts_specs().items():
            rows = []
            for k, o in enumerate(origins):
                f = workflow().add_formula("y ~ date").add_model(spec).fit(train.iloc[:o])
                fc = f.forecast(horizon=10)
                rows.append(
                    pd.DataFrame(
                        {
                            ".pred": fc[".pred"].values,
                            "actual": train["y"].values[o : o + 10],
                            ".fold": k,
                        }
                    )
                )
            full = workflow().add_formula("y ~ date").add_model(spec).fit(train)
            st.add_candidates(
                pd.concat(rows, ignore_index=True), name=name, fitted_models={name: full}
            )
        return st


class TestForecastRefit:
    @pytest.mark.parametrize("meta", [None, "linear"])
    def test_forecast_returns_h_dated_rows(self, ts_stack, ts_series, meta):
        bl = ts_stack.blend_predictions(meta_learner=None if meta is None else linear_reg())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = bl.forecast(h=12)
            members = {n: m.forecast(horizon=12) for n, m in bl.member_models.items()}
        assert len(fc) == 12
        assert list(fc.columns[:2]) == ["date", ".pred"]
        expected_dates = pd.date_range(ts_series["date"].iloc[99], periods=13, freq="D")[1:]
        assert pd.DatetimeIndex(fc["date"]).equals(expected_dates)
        meta_X = pd.DataFrame({n: members[n][".pred"].values for n in bl.meta_columns})
        np.testing.assert_allclose(fc[".pred"].values, bl.meta_learner.predict(meta_X))

    def test_forecast_intervals(self, ts_stack):
        bl = ts_stack.blend_predictions()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = bl.forecast(h=5, alpha=0.1)
        assert {".pred_lower", ".pred_upper"}.issubset(fc.columns)
        width = (fc[".pred_upper"] - fc[".pred_lower"]).values
        assert np.all(width > 0)
        assert np.allclose(width, width[0])
        with pytest.raises(ValueError, match="alpha"):
            bl.forecast(h=5, alpha=1.5)

    def test_refit_on_full_history(self, ts_stack, ts_series):
        bl = ts_stack.blend_predictions()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bl2 = bl.refit(ts_series.iloc[:120].reset_index(drop=True))
            fc = bl2.forecast(h=4)
        assert bl2 is not bl
        assert bl2.meta_learner is bl.meta_learner
        assert bl2.meta_columns == bl.meta_columns
        # Members now end at row 119, so forecasts start the day after.
        assert fc["date"].iloc[0] == ts_series["date"].iloc[120]
        # The original stack's members are untouched.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert bl.forecast(h=1)["date"].iloc[0] == ts_series["date"].iloc[100]

    def test_forecast_needs_member_models(self, reg_split):
        st = _build_stack(reg_split[0])
        bl = st.blend_predictions()
        bare = BlendedStack(stacks=st, meta_learner=bl.meta_learner, feature_names=bl.feature_names)
        with pytest.raises(ValueError, match="No fitted base models"):
            bare.forecast(h=3)
