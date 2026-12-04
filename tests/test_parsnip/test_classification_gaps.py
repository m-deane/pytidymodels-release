"""Classification branches for dashboard mode='both' models, logistic_reg, and binomial GLM."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    boost_tree,
    glm,
    logistic_reg,
    mlp,
    nearest_neighbor,
    pls,
    svm_linear,
    svm_rbf,
)


def _binary_frame(n=60):
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    species = np.where(x1 + 0.5 * x2 > 0, "A", "B")
    return pd.DataFrame({"species": species, "x1": x1, "x2": x2})


def _assert_class_and_prob(fit, data):
    classes = fit.predict(data, type="class")
    probs = fit.predict(data, type="prob")
    assert ".pred_class" in classes.columns
    assert set(classes[".pred_class"]).issubset({"A", "B"})
    prob_cols = [col for col in probs.columns if col.startswith(".pred_")]
    assert prob_cols
    totals = probs[prob_cols].sum(axis=1)
    assert np.allclose(totals, 1.0, atol=1e-5)


@pytest.mark.parametrize(
    "factory,kwargs",
    [
        (svm_rbf, {"cost": 1.0}),
        (svm_linear, {"cost": 1.0}),
        (mlp, {"hidden_units": 4, "epochs": 30, "penalty": 0.1}),
        (nearest_neighbor, {"neighbors": 3}),
        (
            boost_tree,
            {"trees": 12, "tree_depth": 2, "learn_rate": 0.2, "stop_iter": 5, "engine": "xgboost"},
        ),
        (
            boost_tree,
            {"trees": 12, "tree_depth": 2, "learn_rate": 0.2, "stop_iter": 5, "engine": "lightgbm"},
        ),
        (
            boost_tree,
            {"trees": 12, "tree_depth": 2, "learn_rate": 0.2, "stop_iter": 5, "engine": "catboost"},
        ),
        (boost_tree, {"trees": 12, "tree_depth": 2, "learn_rate": 0.2, "engine": "hist_gradient"}),
    ],
)
def test_dashboard_both_models_classify(factory, kwargs):
    engine = kwargs.pop("engine", None)
    data = _binary_frame()
    spec = factory(**kwargs)
    if engine is not None:
        spec = spec.set_engine(engine)
    fit = spec.set_mode("classification").fit(data, "species ~ x1 + x2")
    _assert_class_and_prob(fit, data)


def test_logistic_reg_class_and_prob():
    data = _binary_frame()
    fit = logistic_reg(penalty=0.1).fit(data, "species ~ x1 + x2")
    assert fit.spec.mode == "classification"
    assert fit.fit_data["model_class"] == "LogisticRegression"
    _assert_class_and_prob(fit, data)


def test_glm_binomial_class_and_prob():
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    y = (x > 0).astype(int)
    data = pd.DataFrame({"y": y, "x": x})
    fit = glm(family="binomial").fit(data, "y ~ x")
    classes = fit.predict(data, type="class")
    probs = fit.predict(data, type="prob")
    assert ".pred_class" in classes.columns
    assert set(np.unique(classes[".pred_class"])).issubset({0, 1})
    assert ".pred_0" in probs.columns
    assert ".pred_1" in probs.columns
    assert np.allclose(probs[".pred_0"] + probs[".pred_1"], 1.0)


def test_glm_gaussian_rejects_class_predictions():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0]})
    fit = glm(family="gaussian").fit(data, "y ~ x")
    with pytest.raises(ValueError, match="binomial"):
        fit.predict(data, type="class")


def test_pls_classification():
    data = _binary_frame()
    fit = pls(num_comp=1).set_mode("classification").fit(data, "species ~ x1 + x2")
    _assert_class_and_prob(fit, data)


def test_regression_predict_stays_numeric():
    rng = np.random.default_rng(2)
    data = pd.DataFrame({"y": rng.normal(size=30), "x": rng.normal(size=30)})
    fit = svm_rbf().fit(data, "y ~ x")
    pred = fit.predict(data, type="numeric")
    assert ".pred" in pred.columns
    with pytest.raises(ValueError):
        fit.predict(data, type="class")
