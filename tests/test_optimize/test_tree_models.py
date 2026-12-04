"""Tree models through the existing optimise path. AC-12.

Optional boosting libraries are skipped when they are not installed.
The stored fit is scored with predict() and is not refit.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import bag_tree, boost_tree, decision_tree, extra_trees, rand_forest
from py_workflows import workflow

from py_optimize import OptimizeResult, optimize_inputs


def _frame():
    x = np.linspace(0.0, 1.0, 48)
    z = np.linspace(-1.0, 1.0, 48)
    return pd.DataFrame({"y": 5.0 * x - 0.2 * z, "x": x, "z": z})


def _fit(spec):
    return workflow().add_formula("y ~ x + z").add_model(spec).fit(_frame())


def _assert_optimised(fit):
    probe = pd.DataFrame([{"x": 0.25, "z": 0.0}])
    before = float(fit.predict(probe)[".pred"].iloc[0])
    model_id = id(fit.fit.fit_data["model"])
    result = optimize_inputs(
        fit,
        baseline={"x": 0.1, "z": 0.0},
        decision_vars={"x": (0.0, 1.0)},
        objective="maximize",
        seed=1,
        n_starts=2,
        max_evals=24,
    )
    assert isinstance(result, OptimizeResult)
    assert str(result.method).startswith("tree_milp")
    assert 0.0 - 1e-8 <= result.best_inputs["x"] <= 1.0 + 1e-8
    assert result.improvement >= -1e-8
    assert result.n_evals == len(result.history)
    assert np.isfinite(result.predicted)
    row = pd.DataFrame([{"x": result.best_inputs["x"], "z": 0.0}])
    fresh = float(fit.predict(row)[".pred"].iloc[0])
    assert fresh == pytest.approx(result.predicted, abs=1e-6)
    assert float(fit.predict(probe)[".pred"].iloc[0]) == before
    assert id(fit.fit.fit_data["model"]) == model_id


@pytest.mark.parametrize(
    "engine",
    ["xgboost", "lightgbm", "catboost"],
)
def test_boost_tree_optimise(engine):
    pytest.importorskip(engine)
    spec = boost_tree(trees=8, tree_depth=2, learn_rate=0.2, seed=1, engine=engine)
    _assert_optimised(_fit(spec))


@pytest.mark.parametrize(
    "model_type, spec",
    [
        ("decision_tree", decision_tree(tree_depth=3, min_n=2)),
        ("rand_forest", rand_forest(trees=10, min_n=2)),
        ("extra_trees", extra_trees(trees=10, min_n=2)),
        ("bag_tree", bag_tree(trees=8, tree_depth=3, min_n=2)),
    ],
)
def test_sklearn_tree_optimise(model_type, spec):
    assert spec.model_type == model_type
    _assert_optimised(_fit(spec))
