"""xgboost rule cut points are read from the booster JSON at exact float32 precision."""

import re

import numpy as np
import pandas as pd
import pytest

from py_interpret import rules as rules_mod
from py_interpret.rules import active_predictors, extract_rules, num_trees
from py_parsnip import boost_tree

xgb = pytest.importorskip("xgboost")

_THRESHOLD = re.compile(r"(?:<|>=)\s*(-?[0-9.eE+-]+)")


def _fit(seed=0, n=400, trees=5, depth=4):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.uniform(-3, 3, n)}
    )
    df["y"] = 3.0 * df["x1"] + 2.0 * (df["x2"] > 0.3) + np.sin(df["x3"]) + rng.normal(0, 0.1, n)
    fit = (
        boost_tree(trees=trees, tree_depth=depth)
        .set_engine("xgboost")
        .set_mode("regression")
        .fit(df, "y ~ x1 + x2 + x3")
    )
    return df, fit


def test_rule_thresholds_are_exact_float32_cut_points():
    _, fit = _fit()
    trees, _, _ = rules_mod._xgb_trees(fit)
    exact = {
        float(np.float32(c))
        for t in trees
        for c, left in zip(t["split_conditions"], t["left_children"])
        if left != -1
    }
    seen = set()
    for tree in range(num_trees(fit)):
        for text in extract_rules(fit, tree=tree)["rule"]:
            for raw in _THRESHOLD.findall(text):
                seen.add(float(raw))
    assert seen and seen <= exact
    # the old 8-digit text-dump values were not float32 round-trip exact
    assert all(float(np.float32(v)) == v for v in seen)


def test_rules_route_boundary_rows_like_xgboost():
    """Rows sitting on a cut point and one float32 ulp either side land in xgboost's leaf."""
    df, fit = _fit(seed=3)
    booster = fit.fit_data["model"].get_booster()
    trees, names, _ = rules_mod._xgb_trees(fit)
    cols = list(fit.fit_data["X_train"].columns)
    rng = np.random.default_rng(0)
    base = fit.fit_data["X_train"].to_numpy(dtype=np.float32)[:1].repeat(60, axis=0)
    rows = []
    for t in trees:
        for node, left in enumerate(t["left_children"]):
            if left == -1:
                continue
            cut = np.float32(t["split_conditions"][node])
            for v in (
                cut,
                np.nextafter(cut, np.float32(-np.inf)),
                np.nextafter(cut, np.float32(np.inf)),
            ):
                row = base[rng.integers(0, len(base))].copy()
                row[names.index(names[int(t["split_indices"][node])])] = v
                rows.append(row)
    X32 = np.vstack(rows).astype(np.float32)
    frame = pd.DataFrame(X32.astype(np.float64), columns=cols)
    leaves = booster.predict(xgb.DMatrix(X32, feature_names=cols), pred_leaf=True)
    for tree in range(num_trees(fit)):
        table = extract_rules(fit, tree=tree)
        masks = np.column_stack(
            [np.asarray(frame.eval(text), dtype=bool) for text in table["rule"]]
        )
        assert (masks.sum(axis=1) == 1).all(), "every boundary row must reach exactly one leaf"
        got = table["rule_id"].to_numpy()[masks.argmax(axis=1)]
        np.testing.assert_array_equal(got, leaves[:, tree].astype(int))


def test_values_cover_and_active_predictors_unchanged():
    _, fit = _fit()
    booster = fit.fit_data["model"].get_booster()
    frame = booster.trees_to_dataframe()
    table = extract_rules(fit, tree=1)
    leaf = frame[(frame["Tree"] == 1) & (frame["Feature"] == "Leaf")].sort_values("Node")
    np.testing.assert_allclose(table["value"].to_numpy(), leaf["Gain"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(table["n"].to_numpy(), leaf["Cover"].to_numpy(), rtol=1e-6)
    used = set(frame.loc[frame["Feature"] != "Leaf", "Feature"])
    assert set(active_predictors(fit)) == used
    assert num_trees(fit) == int(frame["Tree"].max()) + 1


def test_categorical_splits_route_listed_categories_right(monkeypatch):
    rng = np.random.default_rng(1)
    n = 500
    X = pd.DataFrame({"c": pd.Categorical(rng.choice(list("abcde"), n)), "x": rng.normal(size=n)})
    y = X["c"].isin(["a", "c"]).astype(float) * 3 + X["x"]
    model = xgb.XGBRegressor(
        n_estimators=1, max_depth=2, enable_categorical=True, tree_method="hist"
    ).fit(X, y)
    fake = type("F", (), {"fit_data": {"model": model}})()
    monkeypatch.setattr(rules_mod, "_training_columns", lambda m: ["c", "x"])
    monkeypatch.setattr(rules_mod, "_original_names", lambda m, cols: list(cols))
    table, _ = rules_mod._xgb_rules(fake, 0)
    text = " | ".join(r["rule"] for r in table)
    assert " in [" in text and "not in [" in text
    codes = X["c"].cat.codes.to_numpy()
    leaves = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_leaf=True)
    for row in table:
        rule = row["rule"]
        match = re.search(r"c (not in|in) \[([0-9, ]*)\]", rule)
        if not match:
            continue
        cats = {int(v) for v in match.group(2).split(",") if v.strip()}
        inside = np.isin(codes, list(cats))
        hit = inside if match.group(1) == "in" else ~inside
        in_leaf = np.asarray(leaves).reshape(len(X), -1)[:, 0].astype(int) == row["rule_id"]
        assert not (in_leaf & ~hit).any(), "a row in this leaf violates the category condition"
