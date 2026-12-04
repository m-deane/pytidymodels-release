"""extract_rules / active_predictors / num_trees on raw fitted tree estimators."""

import numpy as np
import pandas as pd
import pytest

from py_interpret.rules import active_predictors, extract_rules, num_trees
from py_parsnip import boost_tree, decision_tree, rand_forest

FORMULA = "y ~ x1 + x2 + x3 + x4"
COLS = ["x1", "x2", "x3", "x4"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 300
    df = pd.DataFrame({c: rng.normal(size=n) for c in COLS})
    df["y"] = 3.0 * (df["x1"] > 0) + 1.5 * (df["x3"] > 0.5) + rng.normal(scale=0.05, size=n)
    return df


def _same(a, b):
    pd.testing.assert_frame_equal(a, b)


def test_raw_sklearn_forest_matches_parsnip(data):
    fit = (
        rand_forest(trees=5, min_n=5)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    raw = fit.fit_data["model"]
    assert num_trees(raw, feature_names=COLS) == num_trees(fit)
    for index in range(num_trees(fit)):
        _same(extract_rules(raw, tree=index, feature_names=COLS), extract_rules(fit, tree=index))
    assert active_predictors(raw, feature_names=COLS) == active_predictors(fit)
    assert active_predictors(raw, by_tree=True, feature_names=COLS) == active_predictors(
        fit, by_tree=True
    )


def test_raw_sklearn_tree_matches_parsnip_and_names_from_estimator(data):
    fit = decision_tree(tree_depth=3).set_mode("regression").fit(data, FORMULA)
    raw = fit.fit_data["model"]
    _same(extract_rules(raw, feature_names=COLS), extract_rules(fit))
    assert active_predictors(raw, feature_names=COLS) == active_predictors(fit)
    # estimator fitted on a DataFrame records feature_names_in_
    from sklearn.tree import DecisionTreeRegressor

    own = DecisionTreeRegressor(max_depth=3, random_state=0).fit(data[COLS], data["y"])
    assert num_trees(own) == 1
    assert set(active_predictors(own)) <= set(COLS)
    assert len(extract_rules(own)) > 1


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_raw_booster_matches_parsnip(data, engine):
    fit = (
        boost_tree(trees=4, tree_depth=2)
        .set_engine(engine)
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    raw = fit.fit_data["model"]
    assert num_trees(raw, feature_names=COLS) == num_trees(fit)
    _same(extract_rules(raw, tree=1, feature_names=COLS), extract_rules(fit, tree=1))
    assert active_predictors(raw, feature_names=COLS) == active_predictors(fit)


def test_unsupported_raw_type_raises_type_error(data):
    from sklearn.linear_model import LinearRegression

    lin = LinearRegression().fit(data[COLS], data["y"])
    for func in (extract_rules, active_predictors, num_trees):
        with pytest.raises(TypeError, match="LinearRegression"):
            func(lin, feature_names=COLS)
    with pytest.raises(TypeError):
        extract_rules(object())


def test_missing_names_and_misplaced_names(data):
    from sklearn.tree import DecisionTreeRegressor

    nameless = DecisionTreeRegressor(max_depth=2).fit(data[COLS].to_numpy(), data["y"])
    with pytest.raises(ValueError, match="feature_names"):
        extract_rules(nameless)
    assert set(active_predictors(nameless, feature_names=COLS)) <= set(COLS)
    fit = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    with pytest.raises(ValueError, match="feature_names"):
        extract_rules(fit, feature_names=COLS)


def test_native_lightgbm_booster_names_are_read(data):
    lgb = pytest.importorskip("lightgbm")
    params = {"objective": "regression", "verbose": -1, "num_leaves": 4}
    named = lgb.train(params, lgb.Dataset(data[COLS], data["y"]), num_boost_round=3)
    # names recorded by a DataFrame fit are read without feature_names=
    assert set(active_predictors(named)) <= set(COLS)
    assert "x1" in active_predictors(named)
    assert num_trees(named) == 3
    # unnamed numpy input gets lightgbm's Column_N labels: not a recorded name, so it must be asked for
    unnamed = lgb.train(params, lgb.Dataset(data[COLS].to_numpy(), data["y"]), num_boost_round=3)
    with pytest.raises(ValueError, match="feature_names"):
        active_predictors(unnamed)
    assert active_predictors(unnamed, feature_names=COLS) == active_predictors(named)
