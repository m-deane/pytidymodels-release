"""StepNormalize(method='minmax') must not produce NaN/inf on a constant
training column.

sklearn's own MinMaxScaler.transform() guards a zero data_range internally
(_handle_zeros_in_scale: zero range -> divide by 1); the manual
re-implementation in PreparedStepNormalize.bake() did not, so a constant
training column produced NaN at bake (even on the training data itself).
StepScale/StepRange already guard the equivalent case for their own methods.
"""

import numpy as np
import pandas as pd

from py_recipes.steps.normalize import StepNormalize


def test_constant_column_bakes_to_zero_not_nan_on_training_data():
    df = pd.DataFrame({"k": [5.0] * 10, "v": [float(i) for i in range(10)]})
    prepped = StepNormalize(columns=["k", "v"], method="minmax").prep(df)
    baked = prepped.bake(df)

    assert not baked["k"].isna().any()
    assert (baked["k"] == 0.0).all()
    # The varying column is unaffected by the zero-range guard.
    assert baked["v"].min() == 0.0
    assert baked["v"].max() == 1.0


def test_constant_column_bakes_finite_on_new_data_too():
    df_train = pd.DataFrame({"k": [5.0] * 10})
    prepped = StepNormalize(columns=["k"], method="minmax").prep(df_train)

    df_test = pd.DataFrame({"k": [5.0, 6.0, 4.0]})
    baked = prepped.bake(df_test)

    assert np.isfinite(baked["k"]).all()


def test_recipe_method_minmax_constant_column():
    from py_recipes.recipe import Recipe

    df = pd.DataFrame({"k": [3.0] * 6, "y": range(6)})
    rec = Recipe("y ~ k").step_normalize(["k"], method="minmax")
    baked = rec.prep(df).bake(df)
    assert not baked["k"].isna().any()
