"""R-parity rule helpers: text formatters, unit= choice, num_ensemble_members."""

import numpy as np
import pandas as pd
import pytest

from py_interpret import (
    combine_rule_elements,
    extract_rules,
    num_ensemble_members,
    rect_split_to_expr,
    rule_expression,
)
from py_parsnip import (
    C5_rules,
    boost_tree,
    cubist_rules,
    decision_tree,
    linear_reg,
    rand_forest,
    rule_fit,
)

FORMULA = "y ~ x1 + x2 + x3 + x4"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(42)
    n = 400
    df = pd.DataFrame({c: rng.uniform(-3, 3, n) for c in ["x1", "x2", "x3", "x4"]})
    df["y"] = 4.0 * (df["x1"] > 0) + 2.0 * (df["x3"] > 1) + rng.normal(scale=0.05, size=n)
    return df


def test_rect_split_to_expr():
    assert rect_split_to_expr("x1", ">", 0.25) == "x1 > 0.25"
    assert rect_split_to_expr("my col", "<=", 1) == "`my col` <= 1.0"
    with pytest.raises(ValueError, match="operator"):
        rect_split_to_expr("x1", "==", 1)


def test_combine_rule_elements():
    assert combine_rule_elements(["x1 > 0.25", "x3 <= 1.5"]) == "x1 > 0.25 & x3 <= 1.5"
    assert combine_rule_elements([]) == "TRUE"
    assert combine_rule_elements(["TRUE", "x1 > 0"]) == "x1 > 0"


def test_rule_expression_merges_bounds_like_extract_rules(data):
    assert rule_expression([("x1", ">", 0.0), ("x1", ">", 1.0), ("x3", "<=", 1.5)]) == (
        "x1 > 1.0 & x3 <= 1.5"
    )
    assert rule_expression([]) == "TRUE"
    fit = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    # Output of extract_rules is unchanged and parses back through the formatter.
    rules = extract_rules(fit)
    assert list(rules.columns) == ["tree", "rule_id", "rule", "value", "n", "support"]


def test_unit_rule_is_default_and_unchanged(data):
    pytest.importorskip("imodels")
    fit = rule_fit(max_rules=20, tree_depth=2).set_mode("regression").fit(data, FORMULA)
    pd.testing.assert_frame_equal(extract_rules(fit), extract_rules(fit, unit="rule"))


def test_unit_column_aggregates_importance(data):
    pytest.importorskip("imodels")
    fit = rule_fit(max_rules=20, tree_depth=2).set_mode("regression").fit(data, FORMULA)
    per_rule = extract_rules(fit)
    per_col = extract_rules(fit, unit="column")
    assert list(per_col.columns) == ["column", "n_rules", "importance"]
    assert set(per_col["column"]) <= {"x1", "x2", "x3", "x4"}
    assert per_col["importance"].is_monotonic_decreasing
    # Independent recomputation for x1: sum importance of terms mentioning x1.
    import re

    mask = per_rule["rule"].map(lambda t: bool(re.search(r"(?<![\w.])x1(?![\w.(])", t)))
    row = per_col[per_col["column"] == "x1"].iloc[0]
    assert row["n_rules"] == int(mask.sum())
    assert row["importance"] == pytest.approx(per_rule.loc[mask, "importance"].sum())


def test_unit_invalid_and_unsupported(data):
    tree0 = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    with pytest.raises(ValueError, match="unit"):
        extract_rules(tree0, unit="bogus")
    tree = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    with pytest.raises(ValueError, match="rule_fit"):
        extract_rules(tree, unit="column")


def test_num_ensemble_members_trees(data):
    rf = rand_forest(trees=7).set_mode("regression").fit(data, FORMULA)
    assert num_ensemble_members(rf) == 7
    dt = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    assert num_ensemble_members(dt) == 1
    xg = boost_tree(trees=5).set_engine("xgboost").set_mode("regression").fit(data, FORMULA)
    assert num_ensemble_members(xg) == 5


def test_num_ensemble_members_rule_models(data):
    pytest.importorskip("imodels")
    rf = rule_fit(max_rules=20, tree_depth=2).set_mode("regression").fit(data, FORMULA)
    table = extract_rules(rf)
    assert num_ensemble_members(rf) == int((table["term_type"] == "rule").sum())


def test_num_ensemble_members_c5(data):
    c5df = data.copy()
    c5df["y"] = np.where(c5df["x1"] > 0.5, "hi", "lo")
    c5 = C5_rules(trees=1).fit(c5df[["x1", "x2", "y"]], "y ~ x1 + x2")
    assert num_ensemble_members(c5) == len(extract_rules(c5))


def test_rule_fit_column_aggregation_without_imodels(monkeypatch):
    """Aggregation logic on a stub rule table (rule_fit needs imodels to fit)."""
    from types import SimpleNamespace

    from py_interpret import rules as R

    table = pd.DataFrame(
        {
            "rule": ["x1 > 0.5 & x3 <= 1.0", "x1 <= 0.2", "x3", "x1_lag > 2"],
            "term_type": ["rule", "rule", "linear", "rule"],
            "importance": [0.5, 0.25, 0.125, 9.0],
        }
    )
    mfit = SimpleNamespace(
        spec=SimpleNamespace(model_type="rule_fit", engine="imodels", mode="regression")
    )
    monkeypatch.setattr(R, "_coerce_fit", lambda fit, names=None: mfit)
    monkeypatch.setattr(R, "_rule_fit_rules", lambda m: table)
    monkeypatch.setattr(R, "_training_columns", lambda m: ["x1", "x3", "x1_lag"])
    monkeypatch.setattr(R, "_original_names", lambda m, cols: list(cols))
    out = extract_rules(object(), unit="column")
    got = out.set_index("column")
    assert got.loc["x1", "importance"] == 0.75 and got.loc["x1", "n_rules"] == 2
    assert got.loc["x3", "importance"] == 0.625 and got.loc["x3", "n_rules"] == 2
    assert got.loc["x1_lag", "importance"] == 9.0
    assert list(out["column"]) == ["x1_lag", "x1", "x3"]
    assert num_ensemble_members(object()) == 3


def test_num_ensemble_members_cubist(data):
    pytest.importorskip("cubist")
    fit = cubist_rules(committees=1).fit(data, FORMULA)
    assert num_ensemble_members(fit) == len(extract_rules(fit))


def test_num_ensemble_members_stacks(data):
    from py_stacks import SimpleEnsemble

    a = linear_reg().fit(data, FORMULA)
    b = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    assert num_ensemble_members(SimpleEnsemble(models={"a": a, "b": b})) == 2


def test_num_ensemble_members_blended_stack(data):
    from py_stacks import BlendedStack

    a = linear_reg().fit(data, FORMULA)
    b = decision_tree(tree_depth=2).set_mode("regression").fit(data, FORMULA)
    done = BlendedStack(
        stacks=None, meta_learner=None, feature_names=["a", "b"], member_models={"a": a, "b": b}
    )
    assert num_ensemble_members(done) == 2
    pending = BlendedStack(
        stacks=None,
        meta_learner=None,
        feature_names=["a", "b"],
        member_models={"a": a},
        needs_fit_members=True,
    )
    with pytest.raises(ValueError, match="fit_members"):
        num_ensemble_members(pending)


def test_num_ensemble_members_unsupported(data):
    lin = linear_reg().fit(data, FORMULA)
    with pytest.raises(ValueError, match="num_ensemble_members"):
        num_ensemble_members(lin)
    with pytest.raises(TypeError, match="num_ensemble_members"):
        num_ensemble_members(object())
