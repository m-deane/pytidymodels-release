"""skforecast_multiseries: formula predictors are used, unknown series ids are
refused, and in-sample fitted values are reported (issue #549)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("skforecast")

from py_parsnip import linear_reg, rand_forest, recursive_reg


def _promo_panel():
    rng = np.random.default_rng(1)
    rows = []
    for s in ["a", "b", "c"]:
        promo = rng.integers(0, 2, 120)
        rows.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2024-01-01", periods=120),
                    "store": s,
                    "promo": promo,
                    "sales": 50 + 10 * promo + rng.normal(0, 1, 120),
                }
            )
        )
    panel = pd.concat(rows, ignore_index=True)
    return panel[panel.date < "2024-04-20"], panel[panel.date >= "2024-04-20"]


def _spec(base=None, **kwargs):
    base = base if base is not None else rand_forest(trees=30).set_mode("regression")
    kwargs.setdefault("lags", [1, 2])
    return recursive_reg(
        base_model=base, series_col="store", engine="skforecast_multiseries", **kwargs
    )


def test_formula_predictors_are_used_and_listed():
    train, test = _promo_panel()
    with_x = _spec().fit(train, "sales ~ promo + date")
    without = _spec().fit(train, "sales ~ date")

    assert with_x.fit_data["exog_vars"] == ["promo"]
    assert without.fit_data["exog_vars"] == []

    pred_x = with_x.predict(test)
    pred_0 = without.predict(test)
    assert len(pred_x) == len(test)
    assert len(pred_0) == len(test)
    assert not np.allclose(pred_x[".pred"], pred_0[".pred"])

    # promo adds 10 to sales: a model that sees it forecasts far better.
    truth = test.set_index(["date", "store"])["sales"]

    def rmse(pred):
        got = pred.set_index("store", append=True)[".pred"]
        got.index.names = ["date", "store"]
        return float(np.sqrt(((got - truth.reindex(got.index)) ** 2).mean()))

    assert rmse(pred_x) < 2.0
    assert rmse(pred_0) > 4.0


def test_dot_formula_excludes_the_series_column():
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, "sales ~ .")
    assert fit.fit_data["exog_vars"] == ["promo"]
    assert np.isfinite(fit.predict(test)[".pred"]).all()


@pytest.mark.parametrize("formula", ["sales ~ promo + date", "sales ~ date"])
def test_series_with_different_horizons_each_get_their_rows(formula):
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, formula)
    short = test[(test.store != "b") | (test.date < "2024-04-23")]
    preds = fit.predict(short)
    assert preds.groupby("store").size().to_dict() == {"a": 10, "b": 3, "c": 10}
    assert len(preds) == len(short)


def test_missing_exog_column_at_predict_raises():
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, "sales ~ promo + date")
    with pytest.raises(ValueError, match="promo"):
        fit.predict(test.drop(columns=["promo"]))


def test_missing_exog_value_at_predict_raises():
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, "sales ~ promo + date")
    holed = test.copy()
    holed["promo"] = holed["promo"].astype(float)
    holed.loc[holed.index[3], "promo"] = np.nan
    with pytest.raises(ValueError, match="promo.*'a'|'a'.*promo"):
        fit.predict(holed)


def test_exog_fit_needs_series_column_at_predict():
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, "sales ~ promo + date")
    with pytest.raises(ValueError, match="store"):
        fit.predict(test.drop(columns=["store"]))


@pytest.mark.parametrize("formula", ["sales ~ promo + date", "sales ~ date"])
def test_unknown_series_id_raises(formula):
    train, test = _promo_panel()
    fit = _spec(linear_reg()).fit(train, formula)
    with pytest.raises(ValueError) as err:
        fit.predict(test.assign(store="zzz"))
    message = str(err.value)
    assert "zzz" in message
    for known in ["a", "b", "c"]:
        assert repr(known) in message


@pytest.mark.parametrize("differentiation", [None, 1])
def test_in_sample_fitted_values_and_train_metrics_are_finite(differentiation):
    train, _ = _promo_panel()
    fit = _spec(linear_reg(), differentiation=differentiation).fit(train, "sales ~ promo + date")
    outputs, _, stats = fit.extract_outputs()

    lost = 2 + (differentiation or 0)  # rows without a full lag window, per series
    fitted = outputs["fitted"].to_numpy()
    assert np.isnan(fitted).sum() == 3 * lost
    assert np.isfinite(fitted).sum() == len(train) - 3 * lost

    train_stats = stats[stats["split"] == "train"].set_index("metric")["value"]
    rmse = float(train_stats["rmse"])
    assert np.isfinite(rmse)
    resid = (outputs["actuals"] - outputs["fitted"]).dropna()
    assert rmse == pytest.approx(float(np.sqrt((resid**2).mean())))
    if differentiation is None:
        # promo explains the level shift, so the fit is close to the noise sd of 1
        assert rmse < 2.0


def test_fitted_values_equal_one_step_predictions_of_the_fitted_estimator():
    train, _ = _promo_panel()
    fit = _spec(linear_reg()).fit(train, "sales ~ date")
    forecaster = fit.fit_data["forecaster"]
    x_train, y_train = forecaster.create_train_X_y(series=_as_dict(train))[:2]
    estimator = getattr(forecaster, "estimator", None) or forecaster.regressor
    expected = estimator.predict(x_train)

    fitted = fit.fit_data["y_train_pred"]
    assert np.allclose(np.sort(fitted[np.isfinite(fitted)]), np.sort(expected))
    first = train[train.store == "a"]["sales"].to_numpy()
    assert np.isnan(fitted[:2]).all()
    assert np.allclose(fit.fit_data["y_train"][: len(first)], first)


def _as_dict(train):
    return {
        key: group.set_index("date")["sales"].asfreq("D")
        for key, group in train.groupby("store", sort=False)
    }


def test_lags_default_for_multiseries_matches_docstring():
    train, _ = _promo_panel()
    fit = recursive_reg(
        base_model=linear_reg(), series_col="store", engine="skforecast_multiseries"
    ).fit(train, "sales ~ date")
    assert fit.fit_data["lags"] == 1
    doc = recursive_reg.__doc__
    assert "skforecast_multiseries" in doc
    assert "use a single lag" in doc
