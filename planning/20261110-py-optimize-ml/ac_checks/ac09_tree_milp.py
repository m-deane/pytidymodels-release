"""AC-9. Fails on main because method='tree_milp' is not registered.

CatBoost is in scope. The solver caps leaves at 20_000 and time at 30 seconds.
"""
from py_optimize.solvers.tree_milp import MAX_LEAVES, TIME_LIMIT_S

import numpy as np
import pandas as pd

from py_optimize import optimize_inputs
from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.decision_tree import decision_tree
from py_workflows import Workflow


def _frame(n=100):
    rng = np.random.default_rng(1)
    x = np.linspace(-2.0, 2.0, n)
    z = rng.uniform(-2.0, 2.0, n)
    y = 10.0 + 3.0 * x - x**2 + 0.5 * z
    return pd.DataFrame({"x": x, "z": z, "y": y})


def _fit(spec, data):
    return Workflow().add_formula("y ~ x + z").add_model(spec).fit(data)


def _best_leaf_predict(fit):
    """Oracle: interior point of the feasible leaf with the highest predict()."""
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
        pred = fit.predict(pd.DataFrame([row]))
        value = float(pred[".pred"].iloc[0])
        if best is None or value > best:
            best = value
    return best


def main():
    data = _frame()
    fit = _fit(decision_tree(tree_depth=3, min_n=8), data)
    try:
        result = optimize_inputs(
            fit,
            {"x": 0.0, "z": 0.0, "y": 0.0},
            {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
            objective="maximize",
            method="tree_milp",
            seed=1,
        )
    except ValueError as exc:
        raise SystemExit(f"FAIL method rejected: {exc}") from exc
    oracle = _best_leaf_predict(fit)
    if abs(float(result.predicted) - oracle) > 1e-6:
        raise SystemExit(f"readback {result.predicted} != leaf oracle {oracle}")
    if result.method != "tree_milp" or not result.converged or int(result.n_evals) > 3:
        raise SystemExit(f"method/converged/n_evals {result.method} {result.converged} {result.n_evals}")
    if MAX_LEAVES != 20_000 or TIME_LIMIT_S != 30:
        raise SystemExit(f"limits {MAX_LEAVES} {TIME_LIMIT_S}")
    cat = _fit(boost_tree(trees=15, tree_depth=2, learn_rate=0.3, seed=1, engine="catboost"), data)
    cat_result = optimize_inputs(
        cat,
        {"x": 0.0, "z": 0.0, "y": 0.0},
        {"x": (-2.0, 2.0), "z": (-2.0, 2.0)},
        method="tree_milp",
        seed=1,
    )
    if cat_result.method != "tree_milp":
        raise SystemExit(f"catboost method {cat_result.method}")
    print("AC-9 pass")


if __name__ == "__main__":
    main()
