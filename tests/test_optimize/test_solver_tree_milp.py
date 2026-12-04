"""Exact tree MILP. AC-9 and AC-15.

``tree_milp`` returns a point inside the chosen cell whose ``predict()`` matches
a leaf-interior oracle. ``method='auto'`` selects it for an eligible scalar
tree and leaves every other auto path alone.
"""

import types

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    bag_tree,
    boost_tree,
    decision_tree,
    extra_trees,
    linear_reg,
    rand_forest,
)
from py_recipes import recipe
from py_workflows import workflow

from py_optimize import optimize_inputs, optimize_path


def _frame(n=100, seed=1):
    rng = np.random.default_rng(seed)
    x = np.linspace(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    y = 10.0 + 3.0 * x - x**2 + 0.5 * z
    return pd.DataFrame({"x": x, "z": z, "y": y})


def _fit(spec, data=None):
    frame = _frame() if data is None else data
    return workflow().add_formula("y ~ x + z").add_model(spec).fit(frame)


def _tree():
    return _fit(decision_tree(tree_depth=3, min_n=8))


def _best_leaf_predict(fit):
    """Interior point of the feasible leaf with the highest predict()."""
    model = fit.fit.fit_data["model"]
    tree = model.tree_
    parent = {}
    for node in range(tree.node_count):
        left, right = int(tree.children_left[node]), int(tree.children_right[node])
        if left >= 0:
            parent[left] = (node, True)
            parent[right] = (node, False)
    best = None
    for node in range(tree.node_count):
        if int(tree.children_left[node]) != -1:
            continue
        lo = np.full(tree.n_features, -2.0)
        hi = np.full(tree.n_features, 2.0)
        cur = node
        while cur in parent:
            par, is_left = parent[cur]
            feat = int(tree.feature[par])
            thr = float(tree.threshold[par])
            if is_left:
                hi[feat] = min(hi[feat], thr)
            else:
                lo[feat] = max(lo[feat], thr)
            cur = par
        if np.any(hi < lo - 1e-9):
            continue
        point = np.minimum(hi - 1e-4, np.maximum(lo + 1e-4, 0.5 * (lo + hi)))
        row = {"x": float(point[0]), "z": float(point[1]), "y": 0.0}
        value = float(fit.predict(pd.DataFrame([row]))[".pred"].iloc[0])
        if best is None or value > best:
            best = value
    return best


def _optimise(fit, method, objective="maximize", constraints=None, target=None):
    return optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0, "y": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        objective=objective,
        target=target,
        constraints=constraints,
        method=method,
        seed=1,
    )


def test_tree_milp_matches_the_leaf_oracle():
    fit = _tree()
    model_id = id(fit.fit.fit_data["model"])
    result = _optimise(fit, "tree_milp")
    oracle = _best_leaf_predict(fit)
    assert abs(float(result.predicted) - oracle) <= 1e-6
    assert result.method == "tree_milp"
    assert result.converged is True
    assert int(result.n_evals) <= 3
    assert result.n_evals == len(result.history)
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert id(fit.fit.fit_data["model"]) == model_id


def test_leaf_cap_and_time_limit_constants():
    from py_optimize.solvers.tree_milp import MAX_LEAVES, TIME_LIMIT_S, check_limits

    assert MAX_LEAVES == 20_000
    assert TIME_LIMIT_S == 30
    check_limits(MAX_LEAVES)
    with pytest.raises(ValueError, match="20"):
        check_limits(MAX_LEAVES + 1)


def test_time_limit_is_a_hard_refusal(monkeypatch):
    from py_optimize.solvers import tree_milp

    def _stopped(*_args, **kwargs):
        assert kwargs["options"]["time_limit"] == tree_milp.TIME_LIMIT_S
        return types.SimpleNamespace(x=None, success=False, status=1, message="Time limit reached")

    monkeypatch.setattr(tree_milp, "milp", _stopped)
    with pytest.raises(ValueError, match="30|time"):
        _optimise(_tree(), "tree_milp")


def test_catboost_is_accepted():
    pytest.importorskip("catboost")
    fit = _fit(boost_tree(trees=15, tree_depth=2, learn_rate=0.3, seed=1, engine="catboost"))
    result = _optimise(fit, "tree_milp")
    assert result.method == "tree_milp"
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)


@pytest.mark.parametrize(
    "engine",
    ["xgboost", "lightgbm"],
)
def test_boosting_readback_matches_predict(engine):
    pytest.importorskip(engine)
    fit = _fit(boost_tree(trees=8, tree_depth=2, learn_rate=0.3, seed=1, engine=engine))
    result = _optimise(fit, "tree_milp")
    assert result.method == "tree_milp"
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert -2.0 - 1e-8 <= result.best_inputs["x"] <= 2.0 + 1e-8
    assert -2.0 - 1e-8 <= result.best_inputs["z"] <= 2.0 + 1e-8


@pytest.mark.parametrize(
    "spec",
    [
        rand_forest(trees=6, min_n=4),
        extra_trees(trees=6, min_n=4),
        bag_tree(trees=6, tree_depth=3, min_n=4),
    ],
)
def test_sklearn_ensembles_readback_matches_predict(spec):
    fit = _fit(spec)
    result = _optimise(fit, "tree_milp")
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)


def test_auto_selects_tree_milp_for_a_supported_tree():
    result = _optimise(_tree(), "auto")
    assert str(result.method).startswith("tree_milp")


def test_auto_on_linear_reg_stays_exact():
    data = _frame()
    fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(data)
    result = optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        method="auto",
        seed=1,
    )
    assert result.method == "linprog"


def test_auto_on_a_transformed_tree_stays_on_the_heuristic():
    data = _frame()
    rec = recipe("y ~ x + z", data).step_normalize(["x"])
    fit = workflow().add_recipe(rec).add_model(decision_tree(tree_depth=3, min_n=8)).fit(data)
    result = optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        method="auto",
        seed=1,
        max_evals=20,
        n_starts=2,
    )
    assert result.method == "differential_evolution+polish"


def test_tree_milp_refuses_a_transformed_column():
    data = _frame()
    rec = recipe("y ~ x + z", data).step_normalize(["x"])
    fit = workflow().add_recipe(rec).add_model(decision_tree(tree_depth=3, min_n=8)).fit(data)
    with pytest.raises(ValueError, match="transform"):
        optimize_inputs(
            fit,
            {"x": 0.0, "z": 0.0},
            {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
            method="tree_milp",
            seed=1,
        )


def test_tree_milp_refuses_intercept_callable_target_and_a_horizon():
    fit = _tree()
    with pytest.raises(ValueError, match="Intercept"):
        optimize_inputs(
            fit,
            {"x": 0.0, "z": 0.0, "Intercept": 1.0},
            {"Intercept": (0.0, 2.0)},
            method="tree_milp",
            seed=1,
        )
    with pytest.raises(ValueError, match="callable"):
        _optimise(fit, "tree_milp", constraints=lambda row: float(row["x"]) - 1.0)
    with pytest.raises(ValueError, match="target"):
        _optimise(fit, "tree_milp", objective="target", target=8.0)
    with pytest.raises(ValueError, match="scalar"):
        optimize_path(
            fit,
            pd.DataFrame({"x": [0.0], "z": [0.0]}),
            {"x": (-2.0, 2.0)},
            method="tree_milp",
            seed=1,
        )


def test_tree_milp_honours_a_linear_cap():
    fit = _tree()
    result = _optimise(fit, "tree_milp", constraints={"coef": {"x": 1.0, "z": 1.0}, "ub": 0.0})
    assert result.best_inputs["x"] + result.best_inputs["z"] <= 1e-6
    row = pd.DataFrame([{**result.best_inputs, "y": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)


def test_hist_gradient_is_not_a_tree_milp_fit():
    data = _frame(n=40)
    fit = _fit(
        boost_tree(trees=6, tree_depth=2, learn_rate=0.2, seed=1, engine="hist_gradient"),
        data,
    )
    auto = optimize_inputs(
        fit,
        {"x": 0.0, "z": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        method="auto",
        seed=1,
        max_evals=16,
        n_starts=2,
    )
    assert auto.method == "differential_evolution+polish"
    with pytest.raises(ValueError, match="eligible|supported"):
        _optimise(fit, "tree_milp")
