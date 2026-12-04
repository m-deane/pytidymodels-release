"""
Regression tests for library gaps found while writing the sensitivity Part
of the textbook (chapters 34 and 63-69).

Each test reproduces one gap on a small seeded scenario shaped like the
textbook's gasoil crack data: a correlated temp/demand pair, a stocks x temp
interaction, and a held-out tail.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_recipes import recipe
from py_workflows import workflow

from py_sensitivity import (
    IncompatibleMethodError,
    MissingHistoryBufferError,
    PreprocessBridge,
    SensitivityError,
    compare_sensitivity,
    sensitivity,
    sensitivity_caveats,
)
from py_sensitivity.h_statistic import h_statistic
from py_sensitivity.result import SensitivityResult

FORMULA = "crack ~ temp + demand + stocks + freight"


@pytest.fixture(scope="module")
def crack_data():
    rng = np.random.default_rng(3412)
    n = 90
    week = pd.date_range("2023-01-02", periods=n, freq="W-MON")
    season = np.cos(2 * np.pi * np.arange(n) / 52.0)
    temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, n)
    demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, n)
    stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, n)
    freight = rng.uniform(18.0, 42.0, n)
    crack = (
        4.0
        + 0.025 * demand
        - 0.20 * (stocks - 34.0)
        + 0.06 * freight
        + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
        + rng.normal(0, 1.0, n)
    )
    df = pd.DataFrame(
        {
            "week": week,
            "crack": crack,
            "temp": temp,
            "demand": demand,
            "stocks": stocks,
            "freight": freight,
        }
    )
    return df.iloc[:60].reset_index(drop=True), df.iloc[60:].reset_index(drop=True)


@pytest.fixture(scope="module")
def lin_fit(crack_data):
    train, _ = crack_data
    return workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train)


@pytest.fixture(scope="module")
def gbm_fit(crack_data):
    train, _ = crack_data
    spec = boost_tree(trees=40, tree_depth=2, learn_rate=0.1, seed=1).set_mode("regression")
    return workflow().add_formula(FORMULA).add_model(spec).fit(train)


@pytest.fixture(scope="module")
def lag_fit(crack_data):
    """Recipe fit: stocks lagged 1 and 4 weeks, then step_naomit."""
    train, _ = crack_data
    rec = (
        recipe(FORMULA, train)
        .step_lag(["stocks"], lags=[1, 4])
        .step_normalize(["temp", "demand", "freight"])
        .step_naomit()
    )
    return workflow().add_recipe(rec).add_model(linear_reg()).fit(train)


# ---------------------------------------------------------------------- #
# Dispatcher defaults                                                    #
# ---------------------------------------------------------------------- #


def test_defaulted_raw_perturb_does_not_warn(lin_fit, crack_data):
    """pdp defaults perturb='raw'; the user never requested it, so no
    'perturb=raw requested' warning on a plain formula workflow."""
    _, test = crack_data
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = lin_fit.sensitivity(test, method="pdp", grid_resolution=5)
    assert result.perturb == "baked"


def test_explicit_raw_perturb_still_warns(lin_fit, crack_data):
    _, test = crack_data
    with pytest.warns(UserWarning, match="falling back to perturb='baked'"):
        lin_fit.sensitivity(test, method="pdp", perturb="raw", grid_resolution=5)


def test_recipe_default_variables_exclude_outcome_and_date(lag_fit, crack_data):
    _, test = crack_data
    names = [b.name for b in PreprocessBridge(lag_fit).resolve_variables()]
    assert "crack" not in names
    assert "week" not in names
    assert {"temp", "demand", "stocks", "freight"} <= set(names)
    # The shock engines used to raise TypeError on the datetime column.
    tornado = lag_fit.sensitivity(test, method="tornado")
    assert set(tornado.scores["feature"]) == {"temp", "demand", "stocks", "freight"}


def test_recipe_outcome_still_resolvable_by_name(lag_fit):
    bindings = PreprocessBridge(lag_fit).resolve_variables(user_names=["crack"])
    assert [b.name for b in bindings] == ["crack"]


# ---------------------------------------------------------------------- #
# PFI metric names                                                       #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "metric", ["r_squared", "r2", "neg_mse", "mse", "neg_mean_squared_error", "rmse"]
)
@pytest.mark.parametrize("perturb", ["baked", "raw"])
def test_pfi_metric_names_agree_across_perturb(lag_fit, crack_data, metric, perturb):
    _, test = crack_data
    result = lag_fit.sensitivity(test, method="pfi", metric=metric, perturb=perturb, n_repeats=3)
    assert result.scores["importance"].notna().all()


def test_pfi_metric_alias_matches_sklearn_name(lin_fit, crack_data):
    _, test = crack_data
    a = lin_fit.sensitivity(test, method="pfi", metric="neg_mse", n_repeats=3)
    b = lin_fit.sensitivity(test, method="pfi", metric="neg_mean_squared_error", n_repeats=3)
    pd.testing.assert_series_equal(a.scores["importance"], b.scores["importance"])


def test_importance_over_resamples_pfi_accepts_rmse(crack_data):
    from py_rsample import vfold_cv
    from py_sensitivity import importance_over_resamples

    train, _ = crack_data
    wf = workflow().add_formula(FORMULA).add_model(linear_reg())
    folds = vfold_cv(train, v=2)
    stab = importance_over_resamples(wf, folds, method="pfi", metric="rmse", n_repeats=2)
    assert stab.summary["mean"].notna().all()


# ---------------------------------------------------------------------- #
# confidence_intervals                                                   #
# ---------------------------------------------------------------------- #


def test_pfi_ci_uses_sample_sd(lin_fit, crack_data):
    """importance_std is np.std(ddof=0); the t-interval needs the sample sd."""
    from scipy import stats

    _, test = crack_data
    result = lin_fit.sensitivity(test, method="pfi", n_repeats=10)
    ci = result.confidence_intervals()
    n = 10
    half = stats.t.ppf(0.975, n - 1) * result.scores["importance_std"] * np.sqrt(n / (n - 1))
    half = half / np.sqrt(n)
    np.testing.assert_allclose(ci["ci_upper"] - ci["importance"], half, rtol=1e-12)


@pytest.mark.parametrize("method", ["oat", "morris", "pdp_2d"])
def test_ci_is_nan_when_std_is_not_repeat_noise(lin_fit, crack_data, method):
    if method == "morris":
        pytest.importorskip("SALib")
    _, test = crack_data
    kwargs = {"pairs": [("stocks", "temp")], "grid_resolution": 4} if method == "pdp_2d" else {}
    result = lin_fit.sensitivity(test, method=method, **kwargs)
    assert result.scores["importance_std"].notna().any()
    ci = result.confidence_intervals()
    assert ci["ci_lower"].isna().all()
    assert ci["ci_upper"].isna().all()


def test_ci_without_n_repeats_is_nan():
    scores = pd.DataFrame({"feature": ["x"], "importance": [0.5], "importance_std": [0.1]})
    ci = SensitivityResult(method="pfi", perturb="baked", scores=scores).confidence_intervals()
    assert ci["ci_lower"].isna().all()


def test_compare_ci_uses_per_fit_n_repeats(lin_fit, gbm_fit, crack_data):
    _, test = crack_data
    cmp = compare_sensitivity({"linear": lin_fit, "boosted": gbm_fit}, test, n_repeats=4)
    assert cmp.metadata["n_repeats"] == 4
    ci = cmp.confidence_intervals()
    single = lin_fit.sensitivity(test, method="pfi", n_repeats=4).confidence_intervals()
    lin_rows = ci[ci["model_id"] == "linear"].set_index("feature")
    np.testing.assert_allclose(
        lin_rows.loc[single["feature"], "ci_lower"].to_numpy(),
        single["ci_lower"].to_numpy(),
    )
    agg = ci[ci["model_id"] == "__aggregate__"]
    assert len(agg) > 0
    assert agg["ci_lower"].isna().all()


# ---------------------------------------------------------------------- #
# compare_sensitivity metadata                                           #
# ---------------------------------------------------------------------- #


def test_compare_aggregate_metadata_none_when_no_rows(lin_fit, gbm_fit, crack_data):
    _, test = crack_data
    cmp = compare_sensitivity({"linear": lin_fit, "boosted": gbm_fit}, test, method="elasticity")
    assert (cmp.scores["model_id"] == "__aggregate__").sum() == 0
    assert cmp.metadata["aggregate"] is None


def test_compare_n_fits_included_is_integer(lin_fit, crack_data):
    train, test = crack_data
    other = workflow().add_formula("crack ~ demand + stocks").add_model(linear_reg()).fit(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp = compare_sensitivity(
            {"full": lin_fit, "short": other}, test, n_repeats=2, allow_partial_aggregate=True
        )
    agg = cmp.scores[cmp.scores["model_id"] == "__aggregate__"]
    assert pd.api.types.is_integer_dtype(cmp.scores["n_fits_included"])
    assert agg.set_index("feature").loc["temp", "n_fits_included"] == 1


# ---------------------------------------------------------------------- #
# importance_over_resamples(method="shap")                                #
# ---------------------------------------------------------------------- #


def test_shap_stability_rejects_tree_importances(crack_data):
    from py_rsample import vfold_cv
    from py_sensitivity import importance_over_resamples

    train, _ = crack_data
    spec = boost_tree(trees=20, tree_depth=2, seed=1).set_mode("regression")
    wf = workflow().add_formula(FORMULA).add_model(spec)
    with pytest.raises(SensitivityError, match="linear coefficient"):
        importance_over_resamples(wf, vfold_cv(train, v=2), method="shap")


# ---------------------------------------------------------------------- #
# 2-D methods and h_statistic: unresolved pairs                          #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["pdp_2d", "ale_2d"])
def test_2d_unresolved_pair_warns_and_counts_scored(gbm_fit, crack_data, method):
    _, test = crack_data
    kwargs = {"grid_resolution": 4} if method == "pdp_2d" else {"n_bins": 4}
    pairs = [("stocks", "stock"), ("freight", "demand")]
    with pytest.warns(UserWarning, match="stock"):
        result = gbm_fit.sensitivity(test, method=method, pairs=pairs, **kwargs)
    assert len(result.scores) == 1
    assert result.metadata["n_pairs"] == 1


def test_h_statistic_unresolved_pair_warns(gbm_fit, crack_data):
    _, test = crack_data
    with pytest.warns(UserWarning, match="nope"):
        out = h_statistic(
            gbm_fit,
            test,
            [("stocks", "nope"), ("stocks", "temp")],
            target="crack",
            grid_resolution=4,
        )
    assert len(out) == 1


def test_2d_on_time_series_fit_raises_incompatible(crack_data):
    from py_parsnip import arima_reg

    train, test = crack_data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        afit = (
            workflow()
            .add_formula("crack ~ week + demand + stocks")
            .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
            .fit(train)
        )
    for method in ("pdp_2d", "ale_2d"):
        with pytest.raises(IncompatibleMethodError):
            afit.sensitivity(
                test, method=method, pairs=[("demand", "stocks")], variables=["demand", "stocks"]
            )


# ---------------------------------------------------------------------- #
# Caveats                                                                #
# ---------------------------------------------------------------------- #


def test_morris_caveat_is_not_permutation_wording(crack_data):
    _, test = crack_data
    caveats = sensitivity_caveats("morris", test, target="crack")
    msg = [c for c in caveats if c["code"] == "correlated_features"][0]["message"]
    assert "permutation" not in msg
    assert "min" in msg and "max" in msg


# ---------------------------------------------------------------------- #
# History buffers                                                        #
# ---------------------------------------------------------------------- #


def test_bake_with_history_keeps_every_eval_row_after_naomit(lag_fit, crack_data):
    _, test = crack_data
    bridge = PreprocessBridge(lag_fit)
    baked = bridge.bake_with_history(test)
    assert len(baked) == len(test)
    np.testing.assert_allclose(baked["crack"].to_numpy(), test["crack"].to_numpy())


def test_raw_pfi_scores_every_eval_row(lag_fit, crack_data):
    _, test = crack_data
    raw = lag_fit.sensitivity(test, method="pfi", perturb="raw", n_repeats=2)
    assert raw.scores["n_samples_used"].iloc[0] == len(test)
    # Baseline predictions from the raw path match WorkflowFit.predict.
    from py_sensitivity.engines._common import predict_from_fit

    pred = predict_from_fit(lag_fit, PreprocessBridge(lag_fit), test)
    np.testing.assert_allclose(pred, lag_fit.predict(test)[".pred"].to_numpy())


def test_short_history_buffer_raises(lag_fit, crack_data):
    train, test = crack_data
    bridge = PreprocessBridge(lag_fit, history_buffer=train.tail(2))
    assert bridge.required_history() == 4
    with pytest.raises(MissingHistoryBufferError, match="4"):
        bridge.bake_with_history(test)


# ---------------------------------------------------------------------- #
# Shock engines report the strategy they used                            #
# ---------------------------------------------------------------------- #


@pytest.mark.parametrize("method", ["oat", "tornado", "elasticity"])
def test_shock_engines_report_raw_on_recipe_fit(lag_fit, crack_data, method):
    _, test = crack_data
    with pytest.warns(UserWarning, match="always shock"):
        baked = lag_fit.sensitivity(test, method=method, perturb="baked")
    raw = lag_fit.sensitivity(test, method=method, perturb="raw")
    assert baked.perturb == "raw"
    pd.testing.assert_series_equal(baked.scores["importance"], raw.scores["importance"])


def test_shap_refusal_advice_runs_on_arima(crack_data):
    """The NotImplementedError for raw-path engines must recommend a call
    that actually works on such a fit."""
    from py_parsnip import arima_reg

    train, test = crack_data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        afit = (
            workflow()
            .add_formula("crack ~ week + demand + stocks")
            .add_model(arima_reg(non_seasonal_ar=1, non_seasonal_differences=0, non_seasonal_ma=0))
            .fit(train)
        )
    import inspect

    import py_interpret.shap_engine as shap_engine

    # The refusal is only reachable with shap installed; check its text in
    # the source so the advice is covered either way.
    source = inspect.getsource(shap_engine)
    assert "method='pfi', perturb='raw'" in source
    assert "method='pfi')" not in source
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = afit.sensitivity(
            test, method="pfi", perturb="raw", variables=["demand", "stocks"], n_repeats=2
        )
    assert result.scores["importance"].notna().all()
