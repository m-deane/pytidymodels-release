"""Review fix #11: LightGBM accepts formula design-column names.

LightGBM refuses feature names with JSON special characters ("Do not support
special JSON characters in feature name"), which formula columns contain:
categorical dummies ``cat[T.hi]`` and interactions ``a:b``. The engine now fits
on sanitised names, keeps the original -> safe map on the estimator, renames
original-name frames on every prediction, and reports importances under the
original names.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    n = 240
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "cat": rng.choice(["lo", "mid", "hi"], n),
        }
    )
    df["y"] = df["a"] * df["b"] + 2.0 * (df["cat"] == "hi") + rng.normal(0, 0.1, n)
    df["k"] = np.where(df["y"] > df["y"].median(), "high", "low")
    return df


def _reg(trees=40, **kw):
    # One thread: LightGBM's all-cores default crawls on a loaded CI host.
    return (
        boost_tree(trees=trees, **kw)
        .set_engine("lightgbm")
        .set_mode("regression")
        .set_inner_n_jobs(1)
    )


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("y ~ a + cat", {"a", "cat[T.lo]", "cat[T.mid]"}),
        ("y ~ a + b + a:b", {"a", "b", "a:b"}),
        ("y ~ a*b", {"a", "b", "a:b"}),
        ("y ~ a*b + cat", {"a", "b", "a:b", "cat[T.lo]", "cat[T.mid]"}),
    ],
)
def test_formula_columns_fit_predict_and_report_original_names(data, formula, expected):
    fit = _reg().fit(data, formula)

    pred = fit.predict(data.tail(10))
    assert list(pred.columns) == [".pred"]
    assert len(pred) == 10
    assert np.isfinite(pred[".pred"]).all()

    _, coefs, _ = fit.extract_outputs()
    names = set(coefs["variable"])
    assert expected <= names
    # Importances are reported under the formula names, never the sanitised ones.
    assert not any(n.startswith("cat_T_") or n == "a_b" for n in names)

    model = fit.fit_data["model"]
    assert set(model.original_feature_names_) >= expected
    assert all("[" not in n and ":" not in n for n in model.booster_.feature_name())


def test_predictions_match_a_fit_on_renamed_columns(data):
    """Renaming is a pure relabelling: same splits, same predictions."""
    fit = _reg().fit(data, "y ~ a*b + cat")
    X = fit.fit_data["X_train"]
    model = fit.fit_data["model"]

    import lightgbm

    params = {
        k: v for k, v in model.get_params().items() if k in lightgbm.LGBMRegressor().get_params()
    }
    ref = lightgbm.LGBMRegressor(**params)
    safe = [model._pt_name_map[c] for c in X.columns]
    ref.fit(X.set_axis(safe, axis=1), fit.fit_data["y_train"])

    np.testing.assert_allclose(
        model.predict(X), ref.predict(X.set_axis(safe, axis=1)), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(fit.fit_data["fitted"], model.predict(X))


def test_classification_with_dummy_columns(data):
    fit = (
        boost_tree(trees=30)
        .set_engine("lightgbm")
        .set_mode("classification")
        .set_inner_n_jobs(1)
        .fit(data, "k ~ a + b + cat")
    )
    prob = fit.predict(data.head(5), type="prob")
    assert list(prob.columns) == [".pred_high", ".pred_low"]
    np.testing.assert_allclose(prob.sum(axis=1).to_numpy(), 1.0)
    cls = fit.predict(data.head(5), type="class")
    assert set(cls[".pred_class"]) <= {"high", "low"}


def test_early_stopping_and_quantiles_with_dummy_columns(data):
    early = _reg(trees=60, stop_iter=5).fit(data, "y ~ a + cat")
    assert np.isfinite(early.predict(data.head(3))[".pred"]).all()

    quant = _reg(trees=30, quantiles=[0.1, 0.5, 0.9]).fit(data, "y ~ a:b + cat")
    out = quant.predict(data.head(5), type="quantile")
    assert (out[".pred_lower"] <= out[".pred_upper"]).all()


def test_fit_round_trips_through_pickle(data):
    fit = _reg().fit(data, "y ~ a*b + cat")
    restored = pickle.loads(pickle.dumps(fit))
    np.testing.assert_allclose(
        restored.predict(data.tail(5))[".pred"], fit.predict(data.tail(5))[".pred"]
    )
