"""Tests for py_interpret.rules: extract_rules / active_predictors / num_trees."""

import numpy as np
import pandas as pd
import pytest

from py_interpret.rules import active_predictors, extract_rules, num_trees
from py_parsnip import (
    C5_rules,
    bag_tree,
    cubist_rules,
    boost_tree,
    decision_tree,
    extra_trees,
    linear_reg,
    rand_forest,
    rule_fit,
)
from py_workflows import workflow

FORMULA = "y ~ x1 + x2 + x3 + x4"


@pytest.fixture(scope="module")
def data():
    """Only x1 and x3 drive y; x2 and x4 are pure noise."""
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame(
        {
            "x1": rng.uniform(-3, 3, n),
            "x2": rng.normal(size=n),
            "x3": rng.uniform(-3, 3, n),
            "x4": rng.normal(size=n),
        }
    )
    df["y"] = 4.0 * (df["x1"] > 0) + 2.0 * (df["x3"] > 1) + rng.normal(scale=0.05, size=n)
    return df


def _match_matrix(rules: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Boolean (n_rows, n_rules) matrix: does row i satisfy rule j."""
    evaluated = frame.astype(np.float32)
    cols = []
    for text in rules["rule"]:
        if text == "TRUE":
            cols.append(np.ones(len(frame), dtype=bool))
        else:
            cols.append(np.asarray(evaluated.eval(text), dtype=bool))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# decision_tree
# ---------------------------------------------------------------------------


def test_active_predictors_shallow_tree(data):
    fit = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    assert set(active_predictors(fit)) == {"x1", "x3"}


def test_decision_tree_rules_partition_training_data(data):
    fit = decision_tree(tree_depth=4).set_mode("regression").fit(data, FORMULA)
    rules = extract_rules(fit)
    assert list(rules.columns) == ["tree", "rule_id", "rule", "value", "n", "support"]
    assert len(rules) == fit.fit_data["model"].get_n_leaves()

    match = _match_matrix(rules, data[["x1", "x2", "x3", "x4"]])
    assert (match.sum(axis=1) == 1).all()

    preds = fit.predict(data)[".pred"].to_numpy()
    rule_values = rules["value"].to_numpy(dtype=float)[match.argmax(axis=1)]
    np.testing.assert_allclose(rule_values, preds)

    # n / support consistent with the partition
    counts = match.sum(axis=0)
    np.testing.assert_array_equal(counts, rules["n"].to_numpy())
    assert rules["support"].sum() == pytest.approx(1.0)


def test_rule_text_is_readable(data):
    fit = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    rules = extract_rules(fit)
    for text in rules["rule"]:
        assert " & " in text or text.count(" ") == 2
        assert all(op in ("<=", ">") for op in text.split() if op in ("<=", ">", "<", ">="))
        assert "x1" in text or "x3" in text


def test_decision_tree_classification(data):
    df = data.copy()
    df["y"] = np.where(df["x1"] > 0, "hi", "lo")
    fit = decision_tree(tree_depth=3).set_mode("classification").fit(df, FORMULA)
    rules = extract_rules(fit)
    match = _match_matrix(rules, df[["x1", "x2", "x3", "x4"]])
    assert (match.sum(axis=1) == 1).all()
    preds = fit.predict(df, type="class")[".pred_class"].astype(str).to_numpy()
    assigned = rules["value"].astype(str).to_numpy()[match.argmax(axis=1)]
    np.testing.assert_array_equal(assigned, preds)
    assert active_predictors(fit) == ["x1"]


def test_workflow_fit_accepted(data):
    wf = (
        workflow()
        .add_formula(FORMULA)
        .add_model(decision_tree(tree_depth=2).set_mode("regression"))
        .fit(data)
    )
    assert set(active_predictors(wf)) == {"x1", "x3"}
    assert len(extract_rules(wf)) >= 3


def test_original_names_are_mapped_back(data):
    fit = (
        boost_tree(trees=5, tree_depth=2)
        .set_engine("xgboost")
        .set_mode("regression")
        .fit(data, "y ~ x1 + x2 + I(x3 ** 2)")
    )
    used = active_predictors(fit)
    assert "I(x3 ** 2)" in used
    assert "I_x3____2_" not in used
    text = " ".join(extract_rules(fit, tree=0)["rule"])
    assert "I_x3" not in text


# ---------------------------------------------------------------------------
# sklearn ensembles
# ---------------------------------------------------------------------------


def test_rand_forest_tree_selects_different_trees(data):
    fit = (
        rand_forest(trees=10, min_n=5)
        .set_engine("sklearn")
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    assert num_trees(fit) == 10
    r0 = extract_rules(fit, tree=0)
    r1 = extract_rules(fit, tree=1)
    assert (r0["tree"] == 0).all() and (r1["tree"] == 1).all()
    assert not (len(r0) == len(r1) and (r0["rule"].to_numpy() == r1["rule"].to_numpy()).all())

    est = fit.fit_data["model"].estimators_[1]
    X = data[["x1", "x2", "x3", "x4"]]
    match = _match_matrix(r1, X)
    assert (match.sum(axis=1) == 1).all()
    tree_pred = est.predict(X.to_numpy(dtype=np.float32))
    np.testing.assert_allclose(
        r1["value"].to_numpy(dtype=float)[match.argmax(axis=1)], tree_pred, rtol=1e-6
    )

    union = set(active_predictors(fit))
    per_tree = set()
    for t in range(10):
        per_tree |= set(active_predictors(fit, tree=t))
    assert union == per_tree
    assert {"x1", "x3"} <= union


def test_extra_trees_and_bag_tree(data):
    et = extra_trees(trees=5).set_mode("regression").fit(data, FORMULA)
    rules = extract_rules(et, tree=4)
    assert len(rules) > 1 and (rules["tree"] == 4).all()
    assert {"x1", "x3"} <= set(active_predictors(et))

    bag = bag_tree(trees=4).set_mode("regression").fit(data, FORMULA)
    assert num_trees(bag) == 4
    rules = extract_rules(bag, tree=2)
    match = _match_matrix(rules, data[["x1", "x2", "x3", "x4"]])
    assert (match.sum(axis=1) == 1).all()
    assert {"x1", "x3"} <= set(active_predictors(bag))


def test_tree_index_out_of_range(data):
    fit = rand_forest(trees=3).set_engine("sklearn").set_mode("regression").fit(data, FORMULA)
    with pytest.raises(IndexError):
        extract_rules(fit, tree=3)
    single = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    with pytest.raises(IndexError):
        extract_rules(single, tree=1)


# ---------------------------------------------------------------------------
# boosters: rules must reproduce the backend's own leaf assignment
# ---------------------------------------------------------------------------


def test_xgboost_rules_match_pred_leaf(data):
    import xgboost as xgb

    fit = (
        boost_tree(trees=6, tree_depth=3)
        .set_engine("xgboost")
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    assert num_trees(fit) == 6
    booster = fit.fit_data["model"].get_booster()
    X = fit.fit_data["X_train"]
    leaves = booster.predict(xgb.DMatrix(X), pred_leaf=True)
    for t in (0, 3):
        rules = extract_rules(fit, tree=t)
        assert len(rules) > 0 and rules["rule"].str.len().gt(0).all()
        match = _match_matrix(rules, data[["x1", "x2", "x3", "x4"]])
        assert (match.sum(axis=1) == 1).all()
        assigned = rules["rule_id"].to_numpy()[match.argmax(axis=1)]
        np.testing.assert_array_equal(assigned, leaves[:, t])
    assert {"x1", "x3"} <= set(active_predictors(fit))


def test_lightgbm_rules_match_pred_leaf(data):
    fit = (
        boost_tree(trees=6, tree_depth=3, min_n=5)
        .set_engine("lightgbm")
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    model = fit.fit_data["model"]
    X = fit.fit_data["X_train"]
    leaves = model.predict(X, pred_leaf=True)
    rules = extract_rules(fit, tree=2)
    assert len(rules) > 1
    match = _match_matrix(rules, data[["x1", "x2", "x3", "x4"]])
    assert (match.sum(axis=1) == 1).all()
    np.testing.assert_array_equal(rules["rule_id"].to_numpy()[match.argmax(axis=1)], leaves[:, 2])
    np.testing.assert_array_equal(match.sum(axis=0), rules["n"].to_numpy())
    # Sum of the matched leaf values over all trees reproduces the raw score.
    total = np.zeros(len(data))
    for t in range(num_trees(fit)):
        r = extract_rules(fit, tree=t)
        m = _match_matrix(r, data[["x1", "x2", "x3", "x4"]])
        total += r["value"].to_numpy(dtype=float)[m.argmax(axis=1)]
    np.testing.assert_allclose(total, model.predict(X, raw_score=True), rtol=1e-6, atol=1e-6)
    assert {"x1", "x3"} <= set(active_predictors(fit))


def test_catboost_rules_match_leaf_indexes(data):
    fit = (
        boost_tree(trees=6, tree_depth=3)
        .set_engine("catboost")
        .set_mode("regression")
        .fit(data, FORMULA)
    )
    model = fit.fit_data["model"]
    X = fit.fit_data["X_train"]
    leaves = model.calc_leaf_indexes(X)
    rules = extract_rules(fit, tree=1)
    assert len(rules) > 0
    match = _match_matrix(rules, data[["x1", "x2", "x3", "x4"]])
    assert (match.sum(axis=1) == 1).all()
    np.testing.assert_array_equal(rules["rule_id"].to_numpy()[match.argmax(axis=1)], leaves[:, 1])
    assert {"x1", "x3"} <= set(active_predictors(fit))


# ---------------------------------------------------------------------------
# rule_fit and errors
# ---------------------------------------------------------------------------


def test_rule_fit_returns_rule_table(data):
    fit = rule_fit(max_rules=20, tree_depth=2).set_mode("regression").fit(data, FORMULA)
    rules = extract_rules(fit)
    assert {"rule_id", "rule", "term_type", "value", "n", "coefficient", "support"} <= set(
        rules.columns
    )
    assert len(rules) > 0
    assert (rules["coefficient"] != 0).any()
    np.testing.assert_allclose(rules["value"], rules["coefficient"])
    used = set(active_predictors(fit))
    assert used and used <= {"x1", "x2", "x3", "x4"}
    assert "x1" in used


def test_cubist_rules_returns_rule_table(data):
    pytest.importorskip("cubist")
    fit = cubist_rules(committees=1).fit(data, FORMULA)
    rules = extract_rules(fit)
    assert {"committee", "rule_id", "rule", "model", "n", "support"} <= set(rules.columns)
    assert "terms" not in rules.columns
    assert len(rules) == len(fit.fit_data["rules"])
    # Rule conditions are evaluable on the training frame and approximately
    # reproduce the coverage counts (thresholds are printed rounded, so rows
    # near a split boundary may flip: allow 3% of the training rows of slack).
    for _, row in rules.iterrows():
        mask = np.ones(len(data), dtype=bool) if row["rule"] == "TRUE" else data.eval(row["rule"])
        assert abs(int(np.asarray(mask).sum()) - row["n"]) <= 0.03 * len(data)
    # The returned frame is a copy: mutating it leaves the fit unchanged.
    rules.loc[:, "n"] = -1
    assert (fit.fit_data["rules"]["n"] >= 0).all()
    used = set(active_predictors(fit))
    assert used and used <= {"x1", "x2", "x3", "x4"}
    assert "x1" in used


def test_c5_rules_returns_rule_table():
    rng = np.random.default_rng(7)
    n = 300
    df = pd.DataFrame({"x1": rng.uniform(-3, 3, n), "x2": rng.normal(size=n)})
    df["y"] = np.where(df["x1"] > 0.5, "hi", "lo")
    fit = C5_rules(trees=1).fit(df, "y ~ x1 + x2")
    rules = extract_rules(fit)
    assert {"tree", "rule_id", "rule", "value", "n", "support", "confidence"} <= set(rules.columns)
    assert len(rules) > 0
    assert set(rules["value"].astype(str)) <= {"hi", "lo"}
    assert "x1" in active_predictors(fit)


def test_non_tree_model_raises(data):
    fit = linear_reg().fit(data, FORMULA)
    with pytest.raises(ValueError, match="tree models only"):
        extract_rules(fit)
    with pytest.raises(ValueError, match="tree models only"):
        active_predictors(fit)
    with pytest.raises(TypeError):
        extract_rules(object())
