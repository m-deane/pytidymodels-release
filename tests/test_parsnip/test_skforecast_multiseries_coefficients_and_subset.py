"""skforecast_multiseries: the coefficient table lists every fitted feature,
and predict() returns only the series named in new_data.

Before: the table listed the lags only, leaving out the series-level column
``_level_skforecast`` and every exogenous regressor (and, for tree models,
giving importances for the lags alone). A fit without exogenous regressors
returned every trained series from ``predict`` whatever ``new_data`` asked for,
while a fit with regressors returned only the requested ones.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, rand_forest, recursive_reg

pytest.importorskip("skforecast")


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(1)
    frames = []
    for i, store in enumerate(["a", "b", "c"]):
        n = 80
        promo = rng.integers(0, 2, n).astype(float)
        sales = 20 * (i + 1) + np.cumsum(rng.normal(0, 0.5, n)) + 3 * promo
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=n),
                    "store": store,
                    "promo": promo,
                    "sales": sales,
                }
            )
        )
    data = pd.concat(frames, ignore_index=True)
    return data[data["date"] < "2024-03-10"], data[data["date"] >= "2024-03-10"]


def _spec(base=None):
    return recursive_reg(
        base if base is not None else linear_reg(),
        lags=3,
        series_col="store",
        engine="skforecast_multiseries",
    )


@pytest.mark.parametrize("formula", ["sales ~ date", "sales ~ promo + date"])
def test_linear_coefficients_cover_every_estimator_feature(panel, formula):
    train, _ = panel
    fit = _spec().fit(train, formula)
    forecaster = fit.fit_data["forecaster"]
    features = list(forecaster.X_train_features_names_out_)
    _, coefs, _ = fit.extract_outputs()
    table = coefs.set_index("variable")["coefficient"]
    assert [v for v in coefs["variable"] if v != "Intercept"] == features
    np.testing.assert_allclose(table[features].to_numpy(), forecaster.estimator.coef_)


def test_exogenous_coefficient_is_reported(panel):
    train, _ = panel
    _, coefs, _ = _spec().fit(train, "sales ~ promo + date").extract_outputs()
    assert "promo" in coefs["variable"].tolist()
    assert "_level_skforecast" in coefs["variable"].tolist()


def test_tree_importances_cover_every_estimator_feature(panel):
    train, _ = panel
    fit = _spec(rand_forest(trees=20).set_mode("regression")).fit(train, "sales ~ promo + date")
    forecaster = fit.fit_data["forecaster"]
    _, coefs, _ = fit.extract_outputs()
    assert coefs["variable"].tolist() == list(forecaster.X_train_features_names_out_)
    np.testing.assert_allclose(
        coefs["coefficient"].to_numpy(), forecaster.estimator.feature_importances_
    )


def test_predict_without_exog_returns_only_requested_series(panel):
    train, test = panel
    fit = _spec().fit(train, "sales ~ date")
    full = fit.predict(test)
    one = fit.predict(test[test["store"] == "a"])
    assert one["store"].unique().tolist() == ["a"]
    assert len(one) == int((test["store"] == "a").sum())
    np.testing.assert_allclose(
        one[".pred"].to_numpy(), full.loc[full["store"] == "a", ".pred"].to_numpy()
    )


def test_predict_without_exog_keeps_every_series_when_all_are_requested(panel):
    train, test = panel
    full = _spec().fit(train, "sales ~ date").predict(test)
    assert sorted(full["store"].unique()) == ["a", "b", "c"]


def test_predict_without_series_column_still_returns_every_series(panel):
    train, test = panel
    fit = _spec().fit(train, "sales ~ date")
    out = fit.predict(test[test["store"] == "a"].drop(columns=["store"]))
    assert sorted(out["store"].unique()) == ["a", "b", "c"]
