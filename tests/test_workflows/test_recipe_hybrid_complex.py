"""Complex recipes inside Workflow with hybrids and non-linear tuning.

The contracts here are the ones that used to fail or were never covered:
a multi-step recipe that renames or drops rows, a raw-path hybrid, a
standard-path hybrid, and tune_grid on a non-linear model.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import arima_boost, hybrid_model, linear_reg, lm_boost, rand_forest
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_rsample import vfold_cv
from py_tune import finalize_workflow, grid_regular, tune, tune_grid
from py_workflows import workflow
from py_yardstick import mae, metric_set, rmse


def _dated_frame(n=48, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    price = rng.normal(size=n)
    temp = rng.normal(size=n)
    category = np.where(np.arange(n) % 2 == 0, "aa", "bb")
    y = 0.4 * price + 0.2 * temp + rng.normal(scale=0.3, size=n)
    return pd.DataFrame(
        {
            "date": idx,
            "price-diff": price,
            "temp": temp,
            "category": category,
            "y": y,
        }
    )


def _complex_recipe():
    """Lag + row drop + rename-style steps. Date is removed so hybrids must recover it."""
    return (
        recipe()
        .step_lag(["y"], lags=[1])
        .step_naomit()
        .step_normalize(all_numeric_predictors())
        .step_dummy(["category"])
        .step_rm(["date"])
    )


def _surviving_dates(frame):
    """Rows kept by lag-1 + naomit on a frame baked alone, including interior holes."""
    keep = frame["price-diff"].notna()
    keep.iloc[0] = False
    return pd.to_datetime(frame.loc[keep, "date"])


def _forecast_dates(frame):
    """OOS rows kept when training history supplies lag 1. Interior holes still drop."""
    keep = frame["price-diff"].notna()
    return pd.to_datetime(frame.loc[keep, "date"])


class TestComplexRecipeHybrids:
    def test_arima_boost_dates_and_q_names(self):
        train = _dated_frame(60, seed=1)
        test = _dated_frame(24, seed=2)
        test["date"] = pd.date_range(
            train["date"].iloc[-1] + pd.Timedelta(days=1), periods=len(test), freq="D"
        )
        train.loc[8, "price-diff"] = np.nan
        train.loc[21, "price-diff"] = np.nan
        test.loc[test.index[4], "price-diff"] = np.nan

        spec = arima_boost(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
            trees=15,
            tree_depth=2,
            learn_rate=0.1,
        )
        wf = workflow().add_recipe(_complex_recipe()).add_model(spec)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = wf.fit(train)
        empty_exog = [w for w in caught if "without exogenous" in str(w.message)]
        assert empty_exog == []

        expected = _surviving_dates(train)
        got = pd.to_datetime(pd.Series(fit.fit.fit_data["dates"]))
        assert list(got) == list(expected)

        exog = fit.fit.fit_data["exog_vars"]
        assert "price-diff" in exog
        assert all(not str(name).startswith("Q(") for name in exog)

        preds = fit.predict(test)
        expected_oos = _forecast_dates(test)
        assert len(preds) == len(expected_oos)
        assert list(pd.to_datetime(pd.Series(preds.index))) == list(expected_oos)
        assert np.isfinite(preds[".pred"]).all()

    def test_lm_boost_pca_dummy_fit_predict(self):
        frame = _dated_frame(80, seed=3)
        train, test = frame.iloc[:60].copy(), frame.iloc[60:].copy()
        rec = (
            recipe("y ~ .")
            .step_normalize(all_numeric_predictors())
            .step_dummy(["category"])
            .step_pca(num_comp=2)
        )
        spec = lm_boost(trees=15, tree_depth=2, learn_rate=0.1)
        fit = workflow().add_recipe(rec).add_model(spec).fit(train)
        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == len(test)

    def test_hybrid_model_with_pca(self):
        frame = _dated_frame(80, seed=4)
        train, test = frame.iloc[:60].copy(), frame.iloc[60:].copy()
        rec = recipe("y ~ .").step_normalize(all_numeric_predictors()).step_pca(num_comp=2)
        spec = hybrid_model(
            model1=linear_reg(),
            model2=rand_forest(trees=15, min_n=2).set_mode("regression"),
            strategy="residual",
        )
        fit = workflow().add_recipe(rec).add_model(spec).fit(train)
        preds = fit.predict(test)
        assert len(preds) == len(test)
        assert np.isfinite(preds[".pred"]).all()

    def test_supervised_selection_keeps_exog_for_arima_boost(self):
        rng = np.random.default_rng(5)
        n = 80
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "noise_a": rng.normal(size=n),
                "noise_b": rng.normal(size=n),
                "y": rng.normal(size=n),
            }
        )
        rec = (
            recipe("y ~ .")
            .step_normalize(all_numeric_predictors())
            .step_select_for_model(outcome="y", model_type="arima_boost", top_n=5)
        )
        spec = arima_boost(
            non_seasonal_ar=1,
            non_seasonal_differences=0,
            non_seasonal_ma=0,
            trees=10,
            tree_depth=2,
            learn_rate=0.1,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = workflow().add_recipe(rec).add_model(spec).fit(frame.iloc[:60])
        assert not any("without exogenous" in str(w.message) for w in caught)
        exog = fit.fit.fit_data["exog_vars"]
        assert exog
        assert set(exog) <= {"noise_a", "noise_b"}
        preds = fit.predict(frame.iloc[60:])
        assert len(preds) == 20

    def test_linear_reg_control_on_same_complex_recipe(self):
        frame = _dated_frame(80, seed=6)
        train, test = frame.iloc[:60].copy(), frame.iloc[60:].copy()
        rec = (
            recipe("y ~ .")
            .step_impute_median(["price-diff", "temp"])
            .step_normalize(all_numeric_predictors())
            .step_pca(num_comp=2)
        )
        fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(train)
        preds = fit.predict(test)
        assert len(preds) == len(test)
        assert np.isfinite(preds[".pred"]).all()


class TestComplexRecipeTuneNonlinear:
    def test_tune_grid_rand_forest_recipe_and_model(self):
        rng = np.random.default_rng(7)
        n = 60
        frame = pd.DataFrame(
            {
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
                "x3": rng.normal(size=n),
                "y": rng.normal(size=n),
            }
        )
        rec = recipe().step_normalize(all_numeric_predictors()).step_pca(num_comp=tune())
        spec = rand_forest(trees=20, mtry=tune(), min_n=3).set_mode("regression")
        grid = grid_regular(
            {
                "mtry": {"range": (1, 2)},
                "recipe_1_num_comp": {"range": (1, 2)},
            },
            levels=2,
        )
        wf = workflow().add_recipe(rec).add_model(spec)
        results = tune_grid(
            wf,
            resamples=vfold_cv(frame, v=3),
            grid=grid,
            metrics=metric_set(rmse, mae),
        )
        best = results.select_best("rmse", maximize=False)
        assert "mtry" in best
        assert "recipe_1_num_comp" in best
        final = finalize_workflow(wf, best)
        fitted = final.fit(frame.iloc[:45])
        preds = fitted.predict(frame.iloc[45:])
        assert len(preds) == 15
        assert np.isfinite(preds[".pred"]).all()
