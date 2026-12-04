"""Index contract of ModelFit.predict() for standard-path (mold/forge) engines.

A test frame with a non-default index ([10..13]) and one NaN predictor row must
yield predictions labelled by the surviving ORIGINAL labels [10, 12, 13], with
the "rows were excluded" warning. Real fits on seeded data; no mocks.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import py_parsnip as pp

SURVIVORS = [10, 12, 13]


def _reg_frames():
    rng = np.random.RandomState(0)
    n = 60
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    train = pd.DataFrame(
        {"y": 2 + 1.5 * x1 - x2 + rng.normal(scale=0.3, size=n), "x1": x1, "x2": x2}
    )
    train.index = np.arange(100, 100 + n)
    test = pd.DataFrame(
        {"x1": [0.1, np.nan, -0.4, 0.8], "x2": [0.2, 0.3, -0.1, 0.5]}, index=[10, 11, 12, 13]
    )
    return train, test


def _count_frames():
    rng = np.random.RandomState(1)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    train = pd.DataFrame({"y": rng.poisson(np.exp(0.5 + 0.4 * x1 - 0.2 * x2)), "x1": x1, "x2": x2})
    train.index = np.arange(100, 100 + n)
    return train, _reg_frames()[1]


def _class_frames():
    rng = np.random.RandomState(2)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(1.5 * x1 - x2)))
    y = np.where(rng.uniform(size=n) < p, "yes", "no")
    train = pd.DataFrame({"y": pd.Categorical(y), "x1": x1, "x2": x2})
    train.index = np.arange(100, 100 + n)
    return train, _reg_frames()[1]


# (id, factory, frames, extra_types)
REG = "reg"
CNT = "count"
CLS = "class"

CASES = [
    (
        "linear_sklearn",
        lambda: pp.linear_reg().set_engine("sklearn"),
        REG,
        ["conf_int", "pred_int"],
    ),
    (
        "linear_statsmodels",
        lambda: pp.linear_reg().set_engine("statsmodels"),
        REG,
        ["conf_int", "pred_int"],
    ),
    ("poisson_reg", lambda: pp.poisson_reg(), CNT, []),
    ("glm_gaussian", lambda: pp.glm(), REG, ["conf_int", "pred_int"]),
    ("decision_tree", lambda: pp.decision_tree().set_mode("regression"), REG, ["pred_int"]),
    ("rand_forest", lambda: pp.rand_forest(trees=10).set_mode("regression"), REG, ["pred_int"]),
    ("extra_trees", lambda: pp.extra_trees(trees=10).set_mode("regression"), REG, ["pred_int"]),
    ("bag_tree", lambda: pp.bag_tree(trees=5).set_mode("regression"), REG, ["pred_int"]),
    (
        "boost_xgboost",
        lambda: pp.boost_tree(trees=10).set_engine("xgboost").set_mode("regression"),
        REG,
        [],
    ),
    (
        "boost_lightgbm",
        lambda: pp.boost_tree(trees=10).set_engine("lightgbm").set_mode("regression"),
        REG,
        [],
    ),
    (
        "boost_hist",
        lambda: pp.boost_tree(trees=10).set_engine("hist_gradient").set_mode("regression"),
        REG,
        [],
    ),
    (
        "boost_catboost",
        lambda: pp.boost_tree(trees=10).set_engine("catboost").set_mode("regression"),
        REG,
        [],
    ),
    ("zero_inflated", lambda: pp.zero_inflated_reg(), CNT, []),
    ("hurdle", lambda: pp.hurdle_reg(), CNT, []),
    ("pls", lambda: pp.pls(), REG, []),
    ("svm_rbf", lambda: pp.svm_rbf().set_mode("regression"), REG, ["pred_int"]),
    ("svm_linear", lambda: pp.svm_linear().set_mode("regression"), REG, ["pred_int"]),
    ("svm_poly", lambda: pp.svm_poly().set_mode("regression"), REG, ["pred_int"]),
    ("nearest_neighbor", lambda: pp.nearest_neighbor(neighbors=3).set_mode("regression"), REG, []),
    ("mars", lambda: pp.mars().set_mode("regression"), REG, []),
    ("mlp", lambda: pp.mlp(hidden_units=4, epochs=50).set_mode("regression"), REG, []),
    ("bayesian_ridge", lambda: pp.bayesian_ridge(), REG, ["conf_int", "pred_int"]),
    ("huber_reg", lambda: pp.huber_reg(), REG, ["pred_int"]),
    ("quantile_reg", lambda: pp.quantile_reg(), REG, ["pred_int"]),
    ("robust_reg", lambda: pp.robust_reg(), REG, ["conf_int", "pred_int"]),
    ("null_model", lambda: pp.null_model(), REG, ["pred_int"]),
    ("logistic_reg", lambda: pp.logistic_reg(), CLS, ["class", "prob"]),
    ("naive_bayes", lambda: pp.naive_bayes(), CLS, ["class", "prob"]),
    (
        "knn_class",
        lambda: pp.nearest_neighbor(neighbors=5).set_mode("classification"),
        CLS,
        ["class", "prob"],
    ),
    ("tree_class", lambda: pp.decision_tree().set_mode("classification"), CLS, ["class", "prob"]),
]


def _fit(spec, kind):
    train, test = {REG: _reg_frames, CNT: _count_frames, CLS: _class_frames}[kind]()
    return spec.fit(train, "y ~ x1 + x2"), test


def _assert_labels(preds, test, label):
    assert isinstance(preds, pd.DataFrame), label
    assert list(preds.index) == SURVIVORS, f"{label}: index {list(preds.index)}"
    assert len(preds) == 3


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_predict_index_after_nan_row_drop(case):
    name, factory, kind, extra = case
    try:
        spec = factory()
    except (ImportError, ModuleNotFoundError) as exc:
        pytest.skip(f"{name}: {exc}")
    except Exception as exc:  # engine/package missing surfaces at construction
        if "not installed" in str(exc).lower() or "No module" in str(exc):
            pytest.skip(f"{name}: {exc}")
        raise
    try:
        fit, test = _fit(spec, kind)
    except (ImportError, ModuleNotFoundError) as exc:
        pytest.skip(f"{name}: {exc}")

    required = ["class", "prob"] if kind == CLS else ["numeric"]
    optional = [t for t in extra if t not in required]
    checked = []
    for t in required + optional:
        try:
            with pytest.warns(UserWarning, match="dropped"):
                preds = fit.predict(test, type=t)
        except (ValueError, NotImplementedError) as exc:
            # Optional interval types an engine does not support raise explicitly.
            if t in required:
                raise
            assert "type" in str(exc).lower() or "support" in str(exc).lower(), exc
            continue
        _assert_labels(preds, test, f"{name}/{t}")
        checked.append(t)
    assert set(required) <= set(checked)


@pytest.mark.parametrize("case", CASES[:3], ids=[c[0] for c in CASES[:3]])
def test_predict_keeps_input_labels_without_nan(case):
    name, factory, kind, _ = case
    fit, test = _fit(factory(), kind)
    clean = test.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        preds = fit.predict(clean)
    assert list(preds.index) == list(clean.index)
