"""workflow_to_script and to_sql parity."""

import math
import sqlite3

import numpy as np
import pandas as pd
import pytest

from py_parsnip import decision_tree, glm, huber_reg, linear_reg
from py_recipes import recipe
from py_recipes.selectors import all_numeric_predictors
from py_workflows import workflow
from py_workflows.export import sql_extra, to_sql, workflow_to_script


def _frame(n=40, seed=0, with_na=False):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(loc=2.0, size=n),
            "color": rng.choice(["red", "blue"], size=n),
        }
    )
    frame["y"] = 1.5 + 2.0 * frame["x1"] - 0.4 * frame["x2"] + rng.normal(scale=0.05, size=n)
    if with_na:
        frame.loc[frame.index[:2], "x2"] = np.nan
    return frame


def _connect():
    connection = sqlite3.connect(":memory:")
    connection.create_function("ln", 1, math.log)
    connection.create_function("LN", 1, math.log)
    connection.create_function("log", 1, math.log)
    connection.create_function("exp", 1, math.exp)
    connection.create_function("sqrt", 1, math.sqrt)
    connection.create_function("power", 2, math.pow)
    return connection


def _score(sql, data):
    connection = _connect()
    data.to_sql("scoring", connection, index=False)
    values = [row[0] for row in connection.execute(sql).fetchall()]
    connection.close()
    return np.asarray(values, dtype=float)


def _match(fit, data):
    sql = to_sql(fit, table="scoring", dialect="sqlite")
    expected = fit.predict(data)[".pred"].to_numpy(dtype=float)
    got = _score(sql, data)
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)
    return sql


def test_normalize_sqlite_matches_predict():
    train = _frame(50, seed=1)
    test = _frame(15, seed=2)
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_normalize(all_numeric_predictors()))
        .add_model(linear_reg())
        .fit(train)
    )
    sql = _match(fit, test)
    assert 'AS ".pred"' in sql
    assert 'FROM "scoring"' in sql
    assert "SELECT" in sql


def test_center_scale_impute_and_dummy_match_predict():
    train = _frame(60, seed=3, with_na=True)
    test = _frame(12, seed=4, with_na=True)
    fit = (
        workflow()
        .add_recipe(
            recipe(train, "y ~ .")
            .step_impute_mean(["x1", "x2"])
            .step_impute_median(["x1", "x2"])
            .step_center(["x1"])
            .step_scale(["x2"])
            .step_dummy(["color"])
        )
        .add_model(linear_reg())
        .fit(train)
    )
    _match(fit, test)


def test_formula_workflow_matches_predict():
    train = _frame(40, seed=5).drop(columns=["color"])
    test = _frame(10, seed=6).drop(columns=["color"])
    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    _match(fit, test)


def test_unsupported_step_names_itself():
    train = _frame(30, seed=7)
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_pca(num_comp=1))
        .add_model(linear_reg())
        .fit(train)
    )
    with pytest.raises(NotImplementedError, match="step_pca") as raised:
        to_sql(fit)
    message = str(raised.value)
    assert "step_normalize" in message
    assert "step_dummy" in message


def test_unsupported_engine_names_itself():
    train = _frame(30, seed=8).drop(columns=["color"])
    fit = workflow().add_formula("y ~ x1 + x2").add_model(huber_reg()).fit(train)
    with pytest.raises(NotImplementedError, match="huber_reg"):
        to_sql(fit)


def _positive(frame):
    out = frame.copy()
    out["x1"] = np.abs(out["x1"]) + 0.2
    out["x2"] = np.abs(out["x2"]) + 0.2
    out["y"] = 1.2 + 0.4 * np.log(out["x1"]) + 0.2 * np.sqrt(out["x2"])
    return out


def test_log_and_sqrt_match_predict():
    train = _positive(_frame(50, seed=12)).drop(columns=["color"])
    test = _positive(_frame(12, seed=13)).drop(columns=["color"])
    fit = (
        workflow()
        .add_recipe(
            recipe(train, "y ~ .")
            .step_log(["x1"], base=math.e, offset=0.0, inplace=True)
            .step_sqrt(["x2"], inplace=True)
        )
        .add_model(linear_reg())
        .fit(train)
    )
    sql = _match(fit, test)
    assert "LN(" in sql
    assert "SQRT(" in sql


def test_log_base_10_uses_ln_ratio():
    train = _positive(_frame(40, seed=14)).drop(columns=["color"])
    test = _positive(_frame(8, seed=15)).drop(columns=["color"])
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_log(["x1"], base=10.0, offset=1.0, inplace=True))
        .add_model(linear_reg())
        .fit(train)
    )
    sql = _match(fit, test)
    assert "LN(" in sql


def test_mutate_arithmetic_matches_predict():
    train = _frame(40, seed=16).drop(columns=["color"])
    test = _frame(10, seed=17).drop(columns=["color"])
    ratio = lambda frame: frame["x1"] / frame["x2"]
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_mutate({"ratio": ratio}))
        .add_model(linear_reg())
        .fit(train)
    )
    _match(fit, test)


def test_mutate_np_where_names_the_construct():
    train = _frame(20, seed=18).drop(columns=["color"])
    flagged = lambda frame: np.where(frame["x1"] > 0, frame["x1"], 0)
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_mutate({"flagged": flagged}))
        .add_model(linear_reg())
        .fit(train)
    )
    with pytest.raises(NotImplementedError, match="np.where"):
        to_sql(fit)


def test_poly_interact_impute_mode_and_other_match_predict():
    rng = np.random.default_rng(19)
    n = 60
    train = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(loc=1.0, size=n) + 0.5,
            "color": rng.choice(["red", "blue", "green"], size=n, p=[0.45, 0.45, 0.1]),
        }
    )
    train.loc[train.index[:3], "x1"] = np.nan
    train["y"] = 0.5 + train["x1"].fillna(0) * train["x2"] + rng.normal(scale=0.05, size=n)
    test = train.sample(12, random_state=1).drop(columns=["y"]).reset_index(drop=True)
    test.loc[0, "x1"] = np.nan
    test.loc[1, "color"] = "green"
    fit = (
        workflow()
        .add_recipe(
            recipe(train, "y ~ .")
            .step_impute_mode(["x1"])
            .step_other(["color"], threshold=0.2)
            .step_dummy(["color"])
            .step_poly(["x1"], degree=2, inplace=False)
            .step_interact([("x1", "x2")])
        )
        .add_model(linear_reg())
        .fit(train)
    )
    sql = _match(fit, test)
    assert "COALESCE" in sql
    assert "ELSE 'other'" in sql
    assert "POWER" in sql


def test_poisson_glm_matches_predict():
    rng = np.random.default_rng(20)
    x1 = rng.normal(size=80)
    train = pd.DataFrame(
        {
            "x1": x1,
            "y": rng.poisson(np.exp(0.2 + 0.3 * x1)),
        }
    )
    test = pd.DataFrame({"x1": rng.normal(size=15)})
    fit = workflow().add_formula("y ~ x1").add_model(glm(family="poisson")).fit(train)
    sql = _match(fit, test)
    assert "EXP(" in sql


def test_regression_tree_matches_predict():
    train = _frame(80, seed=21).drop(columns=["color"])
    test = _frame(20, seed=22).drop(columns=["color"])
    fit = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(decision_tree(tree_depth=3, min_n=8, cost_complexity=0.0))
        .fit(train)
    )
    sql = _match(fit, test)
    assert "CASE WHEN" in sql


def test_classification_tree_matches_class():
    rng = np.random.default_rng(23)
    x1 = rng.normal(size=90)
    train = pd.DataFrame(
        {
            "x1": x1,
            "x2": rng.normal(size=90),
            "y": np.where(x1 > 0, "high", "low"),
        }
    )
    test = pd.DataFrame({"x1": rng.normal(size=20), "x2": rng.normal(size=20)})
    fit = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(
            decision_tree(tree_depth=3, min_n=6, cost_complexity=0.0).set_mode("classification")
        )
        .fit(train)
    )
    sql = to_sql(fit, table="scoring", dialect="sqlite")
    expected = fit.predict(test, type="class")[".pred_class"].astype(str).tolist()
    connection = _connect()
    test.to_sql("scoring", connection, index=False)
    got = [str(row[0]) for row in connection.execute(sql).fetchall()]
    connection.close()
    assert got == expected


def test_tree_size_guard_names_the_limit(monkeypatch):
    train = _frame(40, seed=24).drop(columns=["color"])
    fit = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(decision_tree(tree_depth=3, min_n=5, cost_complexity=0.0))
        .fit(train)
    )
    # The guard reads this global. Patch the module object: pytest 8's dotted
    # setattr raised AttributeError on the full Python 3.9 run.
    monkeypatch.setattr(sql_extra, "_MAX_TREE_NODES", 1)
    with pytest.raises(NotImplementedError, match="size guard"):
        to_sql(fit)


def test_workflow_to_script_reproduces_predictions():
    train = _frame(40, seed=9)
    test = _frame(12, seed=10)
    fit = (
        workflow()
        .add_recipe(recipe("y ~ .").step_normalize(all_numeric_predictors()))
        .add_model(linear_reg())
        .fit(train)
    )
    script = workflow_to_script(fit)
    assert "step_normalize" in script
    assert "ModelSpec" in script
    namespace = {}
    exec(script, namespace)
    rebuilt = namespace["build_workflow"]().fit(train)
    expected = fit.predict(test)[".pred"].to_numpy(dtype=float)
    got = rebuilt.predict(test)[".pred"].to_numpy(dtype=float)
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)


def test_binomial_logit_matches_predict():
    rng = np.random.default_rng(11)
    n = 80
    x1 = rng.normal(size=n)
    train = pd.DataFrame({"x1": x1, "y": (x1 + rng.normal(scale=0.2, size=n) > 0).astype(int)})
    test = pd.DataFrame({"x1": rng.normal(size=20)})
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ .").step_center(["x1"]))
        .add_model(glm(family="binomial", link="logit"))
        .fit(train)
    )
    _match(fit, test)
