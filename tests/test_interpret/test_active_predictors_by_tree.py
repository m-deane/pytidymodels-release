"""active_predictors(by_tree=True): per-tree used features."""

import numpy as np
import pandas as pd
import pytest

from py_interpret.rules import active_predictors, num_trees
from py_parsnip import boost_tree, decision_tree, rand_forest

FORMULA = "y ~ x1 + x2 + x3 + x4"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({c: rng.normal(size=n) for c in ["x1", "x2", "x3", "x4"]})
    df["y"] = 3.0 * (df["x1"] > 0) + 1.5 * (df["x3"] > 0.5) + rng.normal(scale=0.05, size=n)
    return df


@pytest.fixture(scope="module")
def rf_fit(data):
    return (
        rand_forest(trees=6, min_n=5)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(data, FORMULA)
    )


def test_default_unchanged_and_by_tree_union_matches(rf_fit):
    flat = active_predictors(rf_fit)
    assert isinstance(flat, list)
    assert flat == active_predictors(rf_fit, tree=None, by_tree=False)
    per_tree = active_predictors(rf_fit, by_tree=True)
    assert sorted(set().union(*per_tree.values())) == flat


def test_by_tree_keys_and_single_tree_agreement(rf_fit):
    per_tree = active_predictors(rf_fit, by_tree=True)
    assert list(per_tree) == list(range(num_trees(rf_fit)))
    for index, features in per_tree.items():
        assert features == sorted(features)
        assert features == active_predictors(rf_fit, tree=index)


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_by_tree_boosters(data, engine):
    fit = (
        boost_tree(trees=4, tree_depth=2)
        .set_engine(engine)
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    per_tree = active_predictors(fit, by_tree=True)
    assert len(per_tree) == num_trees(fit) == 4
    assert sorted(set().union(*per_tree.values())) == active_predictors(fit)


def test_decision_tree_single_entry(data):
    fit = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    assert active_predictors(fit, by_tree=True) == {0: active_predictors(fit)}


def test_tree_and_by_tree_together_raises(rf_fit):
    with pytest.raises(ValueError, match="tree.*by_tree"):
        active_predictors(rf_fit, tree=0, by_tree=True)
