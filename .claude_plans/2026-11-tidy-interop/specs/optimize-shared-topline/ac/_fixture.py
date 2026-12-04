"""Shared fixture: two noiseless lines y = slope * spend; A steeper than B.

Oracle: the group prediction at a given spend is slope * spend, computed here
without calling the code under test.
"""
import math

import numpy as np
import pandas as pd

from py_optimize import optimize_shared
from py_parsnip import linear_reg
from py_workflows import workflow

SLOPES = {"A": 2.0, "B": 1.0}
CAP = 10.0


def nested_fit():
    frames = []
    for store, slope in SLOPES.items():
        spend = np.linspace(0.0, 10.0, 40)
        frames.append(pd.DataFrame({"store": store, "y": slope * spend, "spend": spend}))
    return (
        workflow()
        .add_formula("y ~ spend")
        .add_model(linear_reg())
        .fit_nested(pd.concat(frames, ignore_index=True), group_col="store", min_group_size=30)
    )


def run_shared(**kw):
    return optimize_shared(
        nested_fit(),
        baseline={"spend": 0.0},
        decision_vars={"spend": (0.0, 10.0)},
        shared_constraints=[{"coef": {"spend": 1.0}, "ub": CAP}],
        objective="maximize",
        seed=1,
        **kw,
    )


def isnan(x):
    return isinstance(x, float) and math.isnan(x)
