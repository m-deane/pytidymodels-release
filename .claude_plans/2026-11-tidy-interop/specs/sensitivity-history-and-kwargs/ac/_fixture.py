"""Shared fixture for the sensitivity-history-and-kwargs ACs."""
import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())


def frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n).cumsum()
    z = rng.normal(size=n)
    y = 0.5 * x + z + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n), "x": x, "z": z, "y": y})


def prepped(build, df=None):
    from py_recipes import recipe
    df = frame() if df is None else df
    rec = build(recipe("y ~ x + z", df))
    return rec.prep(df).prepared_steps


def workflow_fit(build, df=None):
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflows import workflow
    df = frame() if df is None else df
    rec = build(recipe("y ~ x + z", df)).step_naomit()
    wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
    return wf.fit(df), df


def fail(msg):
    print("FAIL:", msg)
    sys.exit(1)
