"""multi_predict: sub-model predictions must equal refitting with that parameter."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg, multi_predict, nearest_neighbor
from py_workflows import workflow


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    n = 160
    x1, x2, x3 = rng.normal(size=(3, n))
    y = 2.0 * x1 - 1.0 * x2 + 0.5 * x3**2 + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
    return df.iloc[:120].reset_index(drop=True), df.iloc[120:].reset_index(drop=True)


FORMULA = "y ~ x1 + x2 + x3"


def test_knn_neighbors_match_refit(data):
    train, test = data
    fit = (
        nearest_neighbor(neighbors=15)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(train, FORMULA)
    )
    ks = [1, 3, 7, 15]
    res = multi_predict(fit, test, neighbors=ks)
    assert list(res.columns) == ["neighbors", ".pred"]
    assert len(res) == len(ks) * len(test)
    for k in ks:
        ref = (
            nearest_neighbor(neighbors=k)
            .set_engine("sklearn")
            .set_mode("regression")
            .fit(train, FORMULA)
            .predict(test)[".pred"]
            .to_numpy()
        )
        np.testing.assert_allclose(res.loc[res["neighbors"] == k, ".pred"].to_numpy(), ref)


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_boost_tree_trees_match_refit(data, engine):
    pytest.importorskip(engine)
    train, test = data

    def spec(n):
        return (
            boost_tree(trees=n, learn_rate=0.1, tree_depth=3)
            .set_engine(engine)
            .set_mode("regression")
        )

    fit = spec(60).fit(train, FORMULA)
    ks = [5, 20, 60]
    res = multi_predict(fit, test, trees=ks)
    assert list(res.columns) == ["trees", ".pred"]
    for k in ks:
        ref = spec(k).fit(train, FORMULA).predict(test)[".pred"].to_numpy()
        np.testing.assert_allclose(
            res.loc[res["trees"] == k, ".pred"].to_numpy(), ref, rtol=1e-4, atol=1e-4
        )
    # more trees must change the prediction (guards against ignoring the parameter)
    p = res.pivot_table(index=res.index, columns="trees", values=".pred")
    assert not np.allclose(p[5], p[60])


def test_workflow_fit_multi_predict(data):
    train, test = data
    wf = (
        workflow()
        .add_formula(FORMULA)
        .add_model(nearest_neighbor(neighbors=9).set_engine("sklearn").set_mode("regression"))
    )
    wf_fit = wf.fit(train)
    res = wf_fit.multi_predict(test, neighbors=[3, 9])
    direct = wf_fit.predict(test)[".pred"].to_numpy()
    np.testing.assert_allclose(res.loc[res["neighbors"] == 9, ".pred"].to_numpy(), direct)


def test_model_fit_method_matches_function(data):
    train, test = data
    fit = (
        nearest_neighbor(neighbors=9)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(train, FORMULA)
    )
    pd.testing.assert_frame_equal(
        fit.multi_predict(test, neighbors=[2, 4]), multi_predict(fit, test, neighbors=[2, 4])
    )


def test_trees_beyond_fitted_raises(data):
    pytest.importorskip("xgboost")
    train, test = data
    fit = boost_tree(trees=10).set_engine("xgboost").set_mode("regression").fit(train, FORMULA)
    with pytest.raises(ValueError, match="10"):
        multi_predict(fit, test, trees=[5, 11])


def test_neighbors_beyond_training_rows_raises(data):
    train, test = data
    fit = (
        nearest_neighbor(neighbors=5)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(train, FORMULA)
    )
    with pytest.raises(ValueError, match="neighbors"):
        multi_predict(fit, test, neighbors=[5, len(train) + 1])


def test_unsupported_model_names_what_is_supported(data):
    train, test = data
    from py_parsnip import decision_tree

    fit = decision_tree().set_mode("regression").fit(train, FORMULA)
    with pytest.raises(NotImplementedError, match="neighbors"):
        multi_predict(fit, test, penalty=[0.1])


def test_wrong_parameter_for_model_raises(data):
    train, test = data
    fit = (
        nearest_neighbor(neighbors=5)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(train, FORMULA)
    )
    with pytest.raises(ValueError, match="neighbors"):
        multi_predict(fit, test, trees=[1, 2])
    with pytest.raises(ValueError, match="exactly one"):
        multi_predict(fit, test)


def _lin(penalty, mixture):
    return linear_reg(penalty=penalty, mixture=mixture).set_engine("sklearn")


@pytest.mark.parametrize("mixture", [0.0, 1.0, 0.4])
def test_linear_reg_penalty_matches_refit(data, mixture):
    train, test = data
    fit = _lin(0.5, mixture).fit(train, FORMULA)
    pens = [0.01, 0.1, 0.5, 2.0]
    res = multi_predict(fit, test, penalty=pens)
    assert list(res.columns) == ["penalty", ".pred"]
    assert len(res) == len(pens) * len(test)
    for p in pens:
        ref = _lin(p, mixture).fit(train, FORMULA).predict(test)[".pred"].to_numpy()
        np.testing.assert_allclose(
            res.loc[res["penalty"] == p, ".pred"].to_numpy(), ref, rtol=1e-10, atol=1e-10
        )
    piv = res.pivot_table(index=res.index, columns="penalty", values=".pred")
    assert not np.allclose(piv[0.01], piv[2.0])


def test_linear_reg_penalty_leaves_original_fit_unchanged(data):
    train, test = data
    fit = _lin(0.5, 0.4).fit(train, FORMULA)
    before = fit.predict(test)[".pred"].to_numpy().copy()
    multi_predict(fit, test, penalty=[0.01, 3.0])
    np.testing.assert_array_equal(fit.predict(test)[".pred"].to_numpy(), before)
    assert fit.fit_data["model"].alpha == 0.5


def test_linear_reg_penalty_workflow_with_recipe(data):
    from py_recipes import recipe

    train, test = data
    rec = recipe().step_normalize()
    wf = workflow().add_recipe(rec).add_model(_lin(0.3, 0.5))
    wf_fit = wf.fit(train)
    res = wf_fit.multi_predict(test, penalty=[0.05, 0.3])
    for p in (0.05, 0.3):
        ref = (
            workflow()
            .add_recipe(recipe().step_normalize())
            .add_model(_lin(p, 0.5))
            .fit(train)
            .predict(test)[".pred"]
            .to_numpy()
        )
        np.testing.assert_allclose(
            res.loc[res["penalty"] == p, ".pred"].to_numpy(), ref, rtol=1e-10, atol=1e-10
        )


def test_linear_reg_penalty_refuses_unpenalised_fit(data):
    train, test = data
    for spec in (linear_reg().set_engine("sklearn"), _lin(0, 0.5)):
        fit = spec.fit(train, FORMULA)
        with pytest.raises(NotImplementedError, match="penalty"):
            multi_predict(fit, test, penalty=[0.1])


def test_linear_reg_penalty_validates_values(data):
    train, test = data
    fit = _lin(0.5, 1.0).fit(train, FORMULA)
    with pytest.raises(ValueError, match="> 0"):
        multi_predict(fit, test, penalty=[0.1, 0.0])
    with pytest.raises(ValueError, match="at least one"):
        multi_predict(fit, test, penalty=[])
    with pytest.raises(ValueError, match="penalty"):
        multi_predict(fit, test, neighbors=[1])


def test_linear_reg_statsmodels_unsupported(data):
    train, test = data
    fit = linear_reg().set_engine("statsmodels").fit(train, FORMULA)
    with pytest.raises(NotImplementedError, match="statsmodels"):
        multi_predict(fit, test, penalty=[0.1])
