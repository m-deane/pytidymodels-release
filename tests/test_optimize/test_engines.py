"""Solver registry and prediction-surface classification. AC-1 and AC-7."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    bag_tree,
    boost_tree,
    decision_tree,
    extra_trees,
    gen_additive_mod,
    linear_reg,
    rand_forest,
    svm_rbf,
)
from py_workflows import workflow

from py_optimize.engines import list_engines

REQUIRED = {"auto", "differential_evolution", "linprog", "milp"}
COLUMNS = ["engine", "kind", "applies_to", "extra", "available"]


def test_list_engines_names_the_core_solvers():
    frame = list_engines()
    assert list(frame.columns) == COLUMNS
    assert REQUIRED <= set(frame["engine"].astype(str))


def _surface_kind():
    from py_optimize.engines import surface_kind

    return surface_kind


def _increasing():
    x = np.linspace(0.0, 1.0, 40)
    z = np.linspace(-0.5, 0.5, 40)
    return pd.DataFrame({"y": 4.0 * x + 0.25 * z, "x": x, "z": z})


def _fit(spec, data=None):
    frame = _increasing() if data is None else data
    return workflow().add_formula("y ~ x + z").add_model(spec).fit(frame)


def test_surface_kind_is_linear_for_linear_reg(quadratic_fit):
    surface_kind = _surface_kind()
    assert surface_kind(linear_reg()) == "linear"
    assert surface_kind(quadratic_fit) == "linear"


@pytest.mark.parametrize(
    "spec",
    [
        decision_tree(tree_depth=3, min_n=2),
        rand_forest(trees=8, min_n=2),
        extra_trees(trees=8, min_n=2),
        bag_tree(trees=6, tree_depth=3, min_n=2),
        boost_tree(trees=6, tree_depth=2, learn_rate=0.2, seed=1, engine="xgboost"),
        boost_tree(trees=6, tree_depth=2, learn_rate=0.2, seed=1, engine="lightgbm"),
        boost_tree(trees=6, tree_depth=2, learn_rate=0.2, seed=1, engine="catboost"),
        boost_tree(trees=6, tree_depth=2, learn_rate=0.2, seed=1, engine="hist_gradient"),
    ],
)
def test_surface_kind_is_piecewise_constant_for_trees(spec):
    optional = {"xgboost", "lightgbm", "catboost"}
    if spec.engine in optional:
        pytest.importorskip(spec.engine)
    surface_kind = _surface_kind()
    assert surface_kind(spec) == "piecewise_constant"
    assert surface_kind(_fit(spec)) == "piecewise_constant"


def test_surface_kind_is_smooth_for_pygam():
    surface_kind = _surface_kind()
    spec = gen_additive_mod(adjust_deg_free=10)
    assert surface_kind(spec) == "smooth"
    pytest.importorskip("pygam")
    assert surface_kind(_fit(spec)) == "smooth"


def test_surface_kind_is_unknown_otherwise():
    surface_kind = _surface_kind()
    assert surface_kind(svm_rbf()) == "unknown"
    assert surface_kind(object()) == "unknown"
