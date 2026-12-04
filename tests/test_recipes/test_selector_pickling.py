"""Selectors must pickle so fitted workflows using them can be saved and reloaded."""

import io
import pickle

import joblib
import numpy as np
import pandas as pd

from py_parsnip import linear_reg
from py_recipes import recipe
from py_recipes.selectors import (
    all_numeric_predictors,
    all_outcomes,
    has_role,
    matches,
    starts_with,
    union,
)
from py_workflows import workflow


def _df():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=50), "x2": rng.normal(size=50)})
    df["y"] = 2 * df["x1"] + rng.normal(size=50)
    return df


def test_selector_round_trip_keeps_behaviour_and_attributes():
    df = _df()
    for sel in (
        all_numeric_predictors(),
        starts_with("x"),
        matches("^x\\d$"),
        union(starts_with("x"), all_outcomes()),
        has_role("predictor"),
    ):
        clone = pickle.loads(pickle.dumps(sel))
        assert getattr(clone, "role", None) == getattr(sel, "role", None)
        if getattr(sel, "accepts_outcome", False):
            assert clone(df, outcome="y") == sel(df, outcome="y")
        else:
            assert clone(df) == sel(df)


def test_fitted_workflow_with_selector_recipe_round_trips_through_joblib():
    df = _df()
    rec = recipe(df, "y ~ x1 + x2").step_normalize(all_numeric_predictors())
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(df)
    buf = io.BytesIO()
    joblib.dump(fit, buf)
    buf.seek(0)
    reloaded = joblib.load(buf)
    np.testing.assert_allclose(reloaded.predict(df)[".pred"], fit.predict(df)[".pred"])
