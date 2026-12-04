"""auto_ml(formula=...) must restrict the recipe workflows too.

Before: the recipes were always built as ``"<outcome> ~ ."``, so with
``formula="y ~ x1"`` the ``formula_1_*`` workflows used ``x1`` only while the
``basic_*`` workflows used every column.
"""

import numpy as np
import pandas as pd
import pytest

from py_rsample import vfold_cv
from py_workflowsets import auto_ml


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x1": rng.normal(size=120), "x2": rng.normal(size=120)})
    d["y"] = d["x1"] + 5 * d["x2"] + rng.normal(0, 0.1, 120)
    return d


def _board(data, **kwargs):
    result = auto_ml(
        data,
        outcome="y",
        preset="quick",
        cv=vfold_cv(data, v=3, seed=1),
        n_jobs=1,
        verbose=False,
        **kwargs,
    )
    return result.leaderboard().set_index("wflow_id")["rmse_mean"]


def test_recipe_workflow_does_not_use_a_column_left_out_of_the_formula(data):
    board = _board(data, formula="y ~ x1")
    # x2 carries almost all the signal: a workflow that sees it scores near 0.1,
    # one restricted to x1 scores near 5.
    assert board["formula_1_linear_reg"] > 3
    assert board["basic_linear_reg"] > 3
    assert board["basic_linear_reg"] == pytest.approx(board["formula_1_linear_reg"], rel=1e-6)


def test_default_formula_still_uses_every_predictor(data):
    board = _board(data)
    assert board["basic_linear_reg"] < 0.5
    assert board["formula_1_linear_reg"] < 0.5
